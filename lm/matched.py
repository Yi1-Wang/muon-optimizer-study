"""Control hidden-matrix update lengths, keeping directions endogenous.

Run after experiment.py all. Use only training and validation data. Each donor
is the exact original optimizer. At every step, save the Frobenius lengths
of its eight data updates before weight decay. For the other two directions,
restart from the same initialization, evaluate each direction on its OWN
trajectory and transfer only the donor lengths. No test-set evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import experiment as e
import torch
import torch.nn.functional as F

DONORS = ("muon", "adamw", "fro", "nag")
DIRECTIONS = ("muon", "adamw", "h")
NATIVE = {"muon": "muon", "adamw": "adamw", "fro": "h", "nag": "h"}
ROLES = [f"b{b}_{r}" for b in (1, 2) for r in ("qkv", "proj", "up", "down")]


def records(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def raw_direction(opt, j, k):
    """Read P_t from the state just advanced by the baseline optimizer."""
    p = opt.hidden[j]
    if opt.method == "adamw":
        s = opt.adam.state[p]
        if s["step"].item() != k:
            raise ValueError("Adam step counter out of sync")
        b1, b2 = e.ADAM_BETAS
        denom = s["exp_avg_sq"].sqrt() / math.sqrt(1 - b2**k) + 1e-8
        return (s["exp_avg"] / (1 - b1**k)) / denom
    h = torch.lerp(p.grad, opt.buf[j], e.BETA)
    m, n = p.shape
    if opt.method == "muon":
        return e.ns5(h) * math.sqrt(max(1, m / n))
    if opt.method == "fro":
        return h / (h.norm() + 1e-7) * math.sqrt(m)
    return h / (1 - e.BETA)


@torch.no_grad()
def update(opt, k, target):
    # Advance the original optimizer exactly once. This updates all moments
    # and all auxiliary parameters. For a transfer replace just the tentative
    # hidden update, retaining its own newly computed state and the same decay.
    u = e.schedule(k)
    decay = 1 - e.SHRINK * u
    old = [p.clone().mul_(decay) for p in opt.hidden]
    opt.step(u)
    lengths, worst = [], 0.0
    for j, (p, base) in enumerate(zip(opt.hidden, old)):
        direction = raw_direction(opt, j, k)
        norm = direction.norm().item()
        if not (norm > 0 and math.isfinite(norm)):
            raise ArithmeticError(f"Undefined direction at step {k}, layer {j}")
        if target is None:
            length = opt.peak * u * norm
        else:
            length = target[j]
            if not (length > 0 and math.isfinite(length)):
                raise ArithmeticError("Invalid requested norm")
            p.copy_(base).add_(direction, alpha=-length / norm)
        # Difference between desired and actual length, including float32 rounding.
        actual = (base - p).norm().item()
        if not math.isfinite(actual):
            raise ArithmeticError("Nonfinite update")
        worst = max(worst, abs(actual - length) / length)
        lengths.append(length)
    return lengths, worst


def trial(data, seed, donor, method, rates, reference, target):
    train, val, vocab, indices = data
    torch.manual_seed(seed)
    model = e.Model(vocab)
    opt = e.Update(model, method, rates[method])
    idx = e.data_hash(model.parameters())
    if idx != reference["init_hash"] or e.data_hash([indices]) != reference["batches_hash"]:
        raise ValueError("Different initialization or input stream. Recreate paired data first.")
    offsets = torch.arange(e.LENGTH + 1)
    history, error = [], 0.0
    for k in range(1, e.UPDATES + 1):
        b = train[indices[k - 1, :, None] + offsets[None, :]]
        model.zero_grad(set_to_none=True)
        logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), b[:, 1:].reshape(-1))
        loss.backward()
        length, residual = update(opt, k, None if target is None else target[k - 1])
        error = max(error, residual)
        history.append(length)
    ce, acc = e.evaluate(model, val)
    if not math.isfinite(ce):
        raise ArithmeticError("Nonfinite held-out loss")
    if target is None:
        if abs(ce - float(reference["val_ce"])) > 1e-6 or abs(acc - float(reference["val_acc"])) > 1e-6:
            raise ValueError("Baseline differs. Use the same build and thread count as paired.csv.")
    row = dict(seed=seed, donor=donor, direction=NATIVE[method], original=int(target is None),
               steps=e.UPDATES, val_ce=ce, val_acc=acc, max_rel_norm_error=error,
               init_hash=idx, batches_hash=reference["batches_hash"])
    print(f"{seed} {donor} {NATIVE[method]} val={ce:.6f} maxerr={error:.2g}", flush=True)
    return row, history


def group(job):
    root, threads, seed = job
    e.setup(threads)
    train, val, _, vocab = e.load_data()
    data = train, val, vocab, e.sample_starts(train, seed)
    ref = {r["method"]: r for r in records(root / "paired.csv") if int(r["seed"]) == seed}
    rates = json.loads((root / "selected.json").read_text(encoding="utf8"))
    rows, profiles = [], []
    for donor in DONORS:
        native, trace = trial(data, seed, donor, donor, rates, ref[donor], None)
        rows.append(native)
        for k, lengths in enumerate(trace, 1):
            profiles.append(dict(seed=seed, donor=donor, k=k, **dict(zip(ROLES, lengths))))
        for tag in DIRECTIONS:
            if tag != NATIVE[donor]:
                # Fro and NAG have the same unit direction for a given H.
                method = "nag" if tag == "h" else tag
                row, _ = trial(data, seed, donor, method, rates, ref[donor], trace)
                rows.append(row)
    return rows, profiles


def run(root, threads, workers):
    e.fetch()
    jobs = [(root, threads, i) for i in e.PAIRED]
    if workers == 1:
        groups = [group(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            groups = list(pool.map(group, jobs))
    e.export_csv(root / "matched.csv", [r for rows, _ in groups for r in rows])
    e.export_csv(root / "lengths.csv", [r for _, profiles in groups for r in profiles])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=e.HERE / "results")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.out, args.threads, args.workers)
