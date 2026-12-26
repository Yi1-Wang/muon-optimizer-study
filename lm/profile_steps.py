"""Replay all paired runs serially and measure CPU cost and singular spectra.

The timed interval includes batch indexing, gradient reset, forward, backward and
the full optimizer step. No validation, logging, SVD or data download is timed.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import experiment as e
import torch
import torch.nn.functional as F

WARMUP, TIMED = e.WARM, e.UPDATES - e.WARM
LEVEL = 2.0  # Descriptive validation milestone; not used for selection or stopping.
METHODS = ("muon", "adamw", "fro", "nag")
ROLES = ("qkv", "proj", "up", "down")


@torch.no_grad()
def singular_values(seed, k, opt):
    rows = []
    for j, (p, buf) in enumerate(zip(opt.hidden, opt.buf)):
        h = torch.lerp(p.grad, buf, e.BETA)  # buf has already been updated
        raw = torch.linalg.svdvals(h.double())
        out = torch.linalg.svdvals(e.ns5(h).double())

        def stable_rank(s):
            return ((s * s).sum() / s[0] ** 2).item()

        rows.append(
            {
                "seed": seed,
                "k": k,
                "block": j // 4 + 1,
                "role": ROLES[j % 4],
                "rows": p.shape[0],
                "cols": p.shape[1],
                "h_rank": stable_rank(raw),
                "ns_rank": stable_rank(out),
                "h_fro": raw.norm().item(),
                "ns_fro": out.norm().item(),
                "h_op": raw[0].item(),
                "ns_op": out[0].item(),
            }
        )
    return rows


def measure(seed, method, position, alpha, train, vocab, reference):
    torch.manual_seed(seed)
    net = e.Model(vocab)
    updater = e.Update(net, method, alpha)
    offsets = torch.arange(e.LENGTH + 1)
    starts = e.sample_starts(train, seed)
    init_hash = e.data_hash(net.parameters())
    spec, batches = [], []
    total, optim, loss50, accum, elapsed = 0, 0, 0.0, 0.0, 0
    steps_to_level, time_to_level = None, None
    checkpoints = []
    for k in range(1, WARMUP + TIMED + 1):
        begin = perf_counter_ns()
        b = train[starts[k - 1, :, None] + offsets[None, :]]
        net.zero_grad(set_to_none=True)
        logits = net(b[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), b[:, 1:].reshape(-1))
        ce = loss.item()
        loss.backward()
        lr = e.schedule(k)
        split = perf_counter_ns()
        updater.step(lr)
        finish = perf_counter_ns()
        elapsed += finish - begin
        accum += ce
        if k <= 50:
            loss50 += ce
        if k > WARMUP:
            total += finish - begin
            optim += finish - split
        batches.append(
            {
                "seed": seed,
                "method": method,
                "k": k,
                "train_ce": ce,
                "total_ns": finish - begin,
                "optimizer_ns": finish - split,
            }
        )
        if method == "muon" and k in [1, WARMUP, WARMUP + TIMED]:
            spec.extend(singular_values(seed, k, updater))
        if k % e.EVERY == 0:
            checkpoints.append((k, accum / e.EVERY, elapsed))
            accum = 0.0
    # Pair training times with validation losses from the original runs
    # only after checking the entire trace of 50-step training losses.
    for k, mean_ce, wall_ns in checkpoints:
        ref = reference[seed, method, k]
        if abs(mean_ce - float(ref["recent_train_ce"])) > 1.0e-6:
            raise ValueError(
                "Training trajectory differs. Rebuild paired.csv and curves.csv on this platform."
            )
        if float(ref["val_ce"]) < LEVEL and steps_to_level is None:
            steps_to_level, time_to_level = k, wall_ns / 1.0e9
    row = {
        "seed": seed,
        "method": method,
        "position": position,
        "threads": torch.get_num_threads(),
        "warmup": WARMUP,
        "timed": TIMED,
        "peak": alpha,
        "init_hash": init_hash,
        "batches_hash": e.data_hash([starts]),
        "first50_ce": loss50 / 50,
        "step_ms": total / (1e6 * TIMED),
        "update_ms": optim / (1e6 * TIMED),
        "train_s": elapsed / 1.0e9,
        "step_below_2": steps_to_level,
        "train_s_below_2": time_to_level,
    }
    return row, spec, batches


def run(root, threads):
    e.setup(threads)
    train, _, _, vocab = e.load_data()
    rates = json.loads((root / "selected.json").read_text(encoding="utf-8"))
    with (root / "curves.csv").open(encoding="utf-8", newline="") as f:
        reference = {(int(r["seed"]), r["method"], int(r["step"])): r for r in csv.DictReader(f)}
    all_steps, all_spectra, all_times = [], [], []
    for i, seed in enumerate(e.PAIRED):
        shift = i % len(METHODS)
        order = METHODS[shift:] + METHODS[:shift]
        for position, key in enumerate(order, 1):
            row, spec, details = measure(seed, key, position, rates[key], train, vocab, reference)
            print(
                f"{seed} {key} step {row['step_ms']:.3f} ms, opt {row['update_ms']:.3f} ms",
                flush=True,
            )
            all_steps.append(row)
            all_spectra.extend(spec)
            all_times.extend(details)
    e.export_csv(root / "timing.csv", all_steps)
    e.export_csv(root / "spectra.csv", all_spectra)
    e.export_csv(root / "step_times.csv", all_times)
    for key in METHODS:
        grp = [r for r in all_steps if r["method"] == key]
        print(
            key,
            "median ms",
            *[statistics.median(r[f] for r in grp) for f in ("step_ms", "update_ms")],
        )
    for step in [1, WARMUP, WARMUP + TIMED]:
        grp = [r for r in all_spectra if r["k"] == step]
        print(
            step,
            "median stable rank",
            *[statistics.median(r[f] for r in grp) for f in ("h_rank", "ns_rank")],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=e.HERE / "results")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    run(args.out, args.threads)
