"""Paired character-level next-token experiments on Tiny Shakespeare.

The test split is evaluated exactly once per final run and never during selection.
Uses PyTorch's CPU kernels. No accelerator, tokenizer or pretrained weights needed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as mp
import statistics
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from muon_study.paths import CORPUS_PATH

from .config import (
    ADAM_BETAS,
    AUX_LR,
    BATCH,
    BETA,
    BLOCKS,
    EVERY,
    EXTRA,
    GRID,
    HEADS,
    INITIAL,
    LENGTH,
    PAIRED,
    SHRINK,
    TUNING,
    UPDATES,
    WARM,
    D,
)
from .model import Block, Model
from .optimizers import Update, ns5, schedule

# The training and replay modules share this interface.
__all__ = [
    "ADAM_BETAS",
    "AUX_LR",
    "BATCH",
    "BETA",
    "BLOCKS",
    "EVERY",
    "EXTRA",
    "GRID",
    "HEADS",
    "INITIAL",
    "LENGTH",
    "PAIRED",
    "SHRINK",
    "TUNING",
    "UPDATES",
    "WARM",
    "Block",
    "D",
    "Model",
    "Update",
    "data_hash",
    "evaluate",
    "export_csv",
    "fetch",
    "load_data",
    "ns5",
    "run",
    "sample_starts",
    "schedule",
    "setup",
    "single",
]

URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt"
)
DIGEST = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def fetch():
    path = CORPUS_PATH
    raw = path.read_bytes() if path.exists() else urllib.request.urlopen(URL, timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected corpus. Use the original raw bytes without CRLF conversion.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return raw


def load_data():
    text = fetch().decode("ascii")
    n = len(text)
    i, j = n * 90 // 100, n * 95 // 100
    chars = sorted(set(text[:i]))
    assert len(chars) == 65 and set(chars) == set(text)
    ids = {char: k for k, char in enumerate(chars)}
    data = torch.tensor([ids[c] for c in text], dtype=torch.long)
    return data[:i], data[i:j], data[j:], len(chars)


@torch.no_grad()
def evaluate(model, data):
    # Reset context every LENGTH inputs and keep all targets up to the final full block.
    n = (len(data) - 1) // LENGTH * LENGTH
    x, y = data[:n].view(-1, LENGTH), data[1 : n + 1].view(-1, LENGTH)
    total, correct = 0.0, 0
    model.eval()
    for xb, yb in zip(x.split(64), y.split(64), strict=True):
        logits = model(xb)
        total += F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="sum").item()
        correct += (logits.argmax(-1) == yb).sum().item()
    model.train()
    return total / n, correct / n


def data_hash(tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def sample_starts(train, seed):
    sampler = torch.Generator().manual_seed(100000 + seed)
    return torch.randint(len(train) - LENGTH, (UPDATES, BATCH), generator=sampler)


def setup(threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def single(job):
    phase, method, peak, seed, root, threads = job
    setup(threads)
    torch.manual_seed(seed)
    train, val, test, vocab = load_data()
    model = Model(vocab)
    updater = Update(model, method, peak)
    offsets = torch.arange(LENGTH + 1)
    starts = sample_starts(train, seed)
    n = UPDATES if phase != "smoke" else 40
    tag = f"{phase}_{method}_{peak:g}_{seed}"
    meta = {
        "phase": phase,
        "method": method,
        "peak": peak,
        "seed": seed,
        "steps": n,
        "init_hash": data_hash(model.parameters()),
        "batches_hash": data_hash([starts]),
        "n_param": sum(p.numel() for p in model.parameters()),
        "n_hidden": sum(p.numel() for p in updater.hidden),
        "torch": torch.__version__,
        "threads": threads,
    }
    curve = []
    if phase == "paired":
        loss, acc = evaluate(model, val)
        curve.append({"step": 0, "recent_train_ce": None, "val_ce": loss, "val_acc": acc})
    running = 0.0
    start = time.monotonic()
    for k in range(1, n + 1):
        batch = train[starts[k - 1, :, None] + offsets[None, :]]
        model.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        current = loss.item()
        if not math.isfinite(current):
            raise FloatingPointError(f"{tag} diverged at step {k}.")
        running += current
        loss.backward()
        updater.step(schedule(k))
        if k == n or (phase == "paired" and k % EVERY == 0):
            ce, acc = evaluate(model, val)
            curve.append(
                {
                    "step": k,
                    "recent_train_ce": running / (EVERY if phase == "paired" else n),
                    "val_ce": ce,
                    "val_acc": acc,
                }
            )
            running = 0.0
    sec = time.monotonic() - start
    meta.update(val_ce=ce, val_acc=acc, test_ce=None, test_acc=None)
    if phase == "paired":
        meta["test_ce"], meta["test_acc"] = evaluate(model, test)
    target = Path(root) / "runs" / (tag + ".json")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({"meta": meta, "curve": curve}, indent=1) + "\n", encoding="utf-8")
    tmp.replace(target)
    print(f"{tag}  valid={ce:.5f}  test={meta['test_ce']}  {sec:.1f} s", flush=True)
    return meta


def export_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_cached_run(path, phase, method, peak, seed, threads):
    """Reject stale or incomplete records before resuming a batch of runs."""
    record = json.loads(path.read_text(encoding="utf-8"))
    steps = 40 if phase == "smoke" else UPDATES
    expected = {
        "phase": phase,
        "method": method,
        "peak": peak,
        "seed": seed,
        "steps": steps,
        "threads": threads,
        "torch": str(torch.__version__),
    }
    meta = record["meta"]
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{path}: incompatible {key}. Choose a new --out directory.")
    points = record["curve"]
    expected_steps = list(range(0, steps + 1, EVERY)) if phase == "paired" else [steps]
    if [p["step"] for p in points] != expected_steps:
        raise ValueError(f"{path}: incomplete validation history.")
    for p in points:
        if not (math.isfinite(p["val_ce"]) and p["val_ce"] >= 0 and 0 <= p["val_acc"] <= 1):
            raise ValueError(f"{path}: invalid validation values at step {p['step']}.")
        recent = p["recent_train_ce"]
        if p["step"] == 0:
            if recent is not None:
                raise ValueError(f"{path}: unexpected training loss at step zero.")
        elif recent is None or not math.isfinite(recent) or recent < 0:
            raise ValueError(f"{path}: invalid training loss at step {p['step']}.")
    for key in ("val_ce", "val_acc"):
        if meta[key] != points[-1][key]:
            raise ValueError(f"{path}: inconsistent {key}.")
    for key in ("test_ce", "test_acc"):
        if (meta[key] is not None) != (phase == "paired"):
            raise ValueError(f"{path}: unexpected or missing {key}.")
    if phase == "paired" and not (
        math.isfinite(meta["test_ce"]) and meta["test_ce"] >= 0 and 0 <= meta["test_acc"] <= 1
    ):
        raise ValueError(f"{path}: invalid test values.")


def run(phase, args, selected=None):
    root = args.out
    if phase == "paired" and (
        not isinstance(selected, dict)
        or selected.keys() != GRID.keys()
        or not all(
            type(x) in (float, int) and math.isfinite(x) and x > 0 for x in selected.values()
        )
    ):
        raise ValueError("selected.json must contain a positive learning rate for each method.")
    (root / "runs").mkdir(parents=True, exist_ok=True)
    seeds = {"tune": TUNING, "paired": PAIRED, "smoke": [1]}[phase]
    jobs, files = [], []
    for i, seed in enumerate(seeds):
        methods = list(GRID)
        methods = methods[i % len(methods) :] + methods[: i % len(methods)]
        for key in methods:
            rates = (
                GRID[key]
                if phase == "tune"
                else [selected[key] if phase == "paired" else GRID[key][2]]
            )
            for rate in rates:
                path = root / "runs" / f"{phase}_{key}_{rate:g}_{seed}.json"
                files.append(path)
                if args.resume and path.is_file():
                    check_cached_run(path, phase, key, rate, seed, args.threads)
                    continue
                jobs.append((phase, key, rate, seed, root, args.threads))
    if jobs:
        if args.workers == 1:
            for job in jobs:
                single(job)
        else:
            with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
                list(pool.map(single, jobs))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    for seed in seeds:
        subset = [r["meta"] for r in rows if r["meta"]["seed"] == seed]
        if len({(r["init_hash"], r["batches_hash"]) for r in subset}) != 1:
            raise ValueError(f"Inconsistent initial weights or batches for run {seed}.")
    export_csv(root / f"{phase}.csv", [r["meta"] for r in rows])
    if phase == "paired":
        export_csv(
            root / "curves.csv",
            [
                dict(method=r["meta"]["method"], seed=r["meta"]["seed"], **point)
                for r in rows
                for point in r["curve"]
            ],
        )
    if phase == "tune":
        result = {}
        for key, candidates in GRID.items():

            def mean_loss(rate, method=key):
                return statistics.mean(
                    r["meta"]["val_ce"]
                    for r in rows
                    if r["meta"]["method"] == method and r["meta"]["peak"] == rate
                )

            result[key] = min(candidates, key=mean_loss)
            print(key, [(p, round(mean_loss(p), 6)) for p in candidates], "selected", result[key])
        (root / "selected.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
