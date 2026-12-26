"""Paired character-level next-token experiments on Tiny Shakespeare.

The test split is evaluated exactly once per final run and never during selection.
Uses PyTorch's CPU kernels. No accelerator, tokenizer or pretrained weights needed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DIGEST = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
D, HEADS, BLOCKS, LENGTH, BATCH = 96, 4, 2, 64, 16
UPDATES, WARM, EVERY = 1200, 60, 50
BETA, AUX_LR, SHRINK = 0.90, 0.003, 0.0001
ADAM_BETAS = (0.9, 0.95)
TUNING = [811, 823]
PAIRED = [101, 103, 107, 109, 113, 127, 131, 137]
# Five initial candidates; two additional points per method were chosen
# using validation results only. Replays can evaluate the union in one pass.
INITIAL = {
    "muon": [0.0025, 0.005, 0.01, 0.02, 0.04],
    "adamw": [0.0005, 0.001, 0.002, 0.004, 0.008],
    "nag": [0.005, 0.015, 0.045, 0.135, 0.405],
    "fro": [0.000625, 0.00125, 0.0025, 0.005, 0.01],
}
EXTRA = {
    "muon": [0.03, 0.08],
    "adamw": [0.003, 0.006],
    "nag": [0.03, 0.075],
    "fro": [0.0035, 0.0075],
}
GRID = {key: sorted(vals + EXTRA[key]) for key, vals in INITIAL.items()}


def fetch():
    path = HERE / "input.txt"
    raw = path.read_bytes() if path.exists() else urllib.request.urlopen(URL, timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected corpus. Use the original raw bytes without CRLF conversion.")
    if not path.exists():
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


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.up, self.down = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.ln1(x)).view(b, t, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4).unbind()
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(b, t, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.token = nn.Embedding(vocab, D)
        self.pos = nn.Embedding(LENGTH, D)
        self.blocks = nn.Sequential(*[Block() for _ in range(BLOCKS)])
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def groups(self):
        hidden = [p for p in self.blocks.parameters() if p.ndim == 2]
        handles = {id(p) for p in hidden}
        aux = [p for p in self.parameters() if id(p) not in handles]
        assert len(hidden) == 4 * BLOCKS and len(hidden) + len(aux) == len(list(self.parameters()))
        return hidden, aux

    def forward(self, x):
        h = self.token(x) + self.pos(torch.arange(x.size(1)))
        return self.head(self.norm(self.blocks(h)))


def ns5(h):
    """Reference quintic evaluated in float32; shape factor is applied in step()."""
    transposed = h.size(0) > h.size(1)
    x = h.T if transposed else h
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
    return x.T if transposed else x


class Update:
    """Same relative shrinkage for hidden matrices in all four methods."""

    def __init__(self, model, method, peak):
        self.method, self.peak = method, peak
        self.hidden, aux = model.groups()
        self.aux = torch.optim.AdamW(
            aux, lr=AUX_LR, betas=ADAM_BETAS, eps=1e-8, weight_decay=0.0, foreach=False
        )
        if method == "adamw":
            self.adam = torch.optim.AdamW(
                self.hidden,
                lr=peak,
                betas=ADAM_BETAS,
                eps=1e-8,
                weight_decay=SHRINK / peak,
                foreach=False,
            )
        else:
            self.buf = [torch.zeros_like(p) for p in self.hidden]

    @torch.no_grad()
    def step(self, multiplier):
        self.aux.param_groups[0]["lr"] = AUX_LR * multiplier
        self.aux.step()
        eta = self.peak * multiplier
        if self.method == "adamw":
            self.adam.param_groups[0]["lr"] = eta
            self.adam.step()
            return
        for p, buf in zip(self.hidden, self.buf):
            g = p.grad
            buf.lerp_(g, 1 - BETA)
            h = torch.lerp(g, buf, BETA)
            m, n = h.shape
            if self.method == "muon":
                direction = ns5(h) * math.sqrt(max(1, m / n))
            elif self.method == "fro":
                direction = h / (h.norm() + 1e-7) * math.sqrt(m)
            elif self.method == "nag":
                direction = h / (1 - BETA)
            else:
                raise ValueError(self.method)
            p.mul_(1 - SHRINK * multiplier).add_(direction, alpha=-eta)


def schedule(k):
    """k=1,...,UPDATES. Linear warmup then cosine from 1 to 0.1."""
    if k <= WARM:
        return k / WARM
    return 0.55 + 0.45 * math.cos(math.pi * (k - WARM) / (UPDATES - WARM))


@torch.no_grad()
def evaluate(model, data):
    # Reset context every LENGTH inputs and keep all targets up to the final full block.
    n = (len(data) - 1) // LENGTH * LENGTH
    x, y = data[:n].view(-1, LENGTH), data[1 : n + 1].view(-1, LENGTH)
    total, correct = 0.0, 0
    model.eval()
    for xb, yb in zip(x.split(64), y.split(64)):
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


def run(phase, args, selected=None):
    root = args.out
    (root / "runs").mkdir(parents=True, exist_ok=True)
    seeds = {"tune": TUNING, "paired": PAIRED, "smoke": [1]}[phase]
    jobs, files = [], []
    for i, seed in enumerate(seeds):
        methods = list(GRID)
        methods = methods[i % len(methods) :] + methods[: i % len(methods)]
        for key in methods:
            rates = GRID[key] if phase == "tune" else [selected[key] if selected else GRID[key][2]]
            for rate in rates:
                path = root / "runs" / f"{phase}_{key}_{rate:g}_{seed}.json"
                files.append(path)
                if args.resume and path.is_file():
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
        assert len({(r["init_hash"], r["batches_hash"]) for r in subset}) == 1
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "tune", "paired", "all"])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Use only with matching settings.")
    args = parser.parse_args()
    fetch()
    print(
        f"python {sys.version.split()[0]}, torch {torch.__version__}, workers={args.workers}",
        flush=True,
    )
    if args.phase == "all":
        best = run("tune", args)
        run("paired", args, best)
    elif args.phase == "paired":
        run("paired", args, json.loads((args.out / "selected.json").read_text(encoding="utf-8")))
    else:
        run(args.phase, args)
