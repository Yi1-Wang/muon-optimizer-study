"""Replay the first paired minibatch and compare hidden-matrix updates."""

import csv
import math
from statistics import median

import torch
from torch.nn import functional as F

from muon_study.paths import LM_RESULTS

from . import experiment as e


def measure(g, peaks):
    # Zero initial momentum. Use the same two interpolations as Update.step.
    buf = torch.lerp(torch.zeros_like(g), g, 1 - e.BETA)
    h = torch.lerp(g, buf, e.BETA)
    m, n = h.shape
    directions = {
        "muon": e.ns5(h) * math.sqrt(max(1, m / n)),
        "adamw": g / (g.abs() + 1e-8),  # Bias correction at the first step.
        "fro": h / (h.norm() + 1e-7) * math.sqrt(m),
        "nag": h / (1 - e.BETA),
    }
    # E1 measures the share along the leading right singular vector of H.
    v1 = torch.linalg.svd(h.double(), full_matrices=False).Vh[0]
    result = {}
    for name, p in directions.items():
        p = p.double()
        result["e1_" + name] = ((p @ v1).square().sum() / p.square().sum()).item()

    # Use the selected learning rates, excluding decoupled weight decay.
    a, b = (peaks[k] * e.schedule(1) * directions[k].double() for k in ("muon", "fro"))
    for label, order in (("op", 2), ("fro", "fro")):
        # Each update has its own maximizing input for the spectral norm.
        result["muon_to_fro_" + label] = (
            torch.linalg.matrix_norm(a, order) / torch.linalg.matrix_norm(b, order)
        ).item()
    return result


def run(out):
    source = out
    if not (out / "paired.csv").is_file():
        other_records = (
            "runs",
            "smoke.csv",
            "tune.csv",
            "selected.json",
            "curves.csv",
            "timing.csv",
            "step_times.csv",
            "spectra.csv",
            "lengths.csv",
            "matched.csv",
        )
        if any((out / name).exists() for name in other_records):
            raise FileNotFoundError(f"缺少 {out / 'paired.csv'}，请先完成配对训练。")
        source = LM_RESULTS
    print(f"读取配对记录 {source / 'paired.csv'}")
    with (source / "paired.csv").open(encoding="utf-8", newline="") as f:
        paired = list(csv.DictReader(f))
    if len(paired) != len(e.PAIRED) * 4:
        raise ValueError("Unexpected number of paired runs.")
    train, _, _, vocab = e.load_data()
    rows = []
    for seed in e.PAIRED:
        refs = [r for r in paired if int(r["seed"]) == seed]
        peaks = {r["method"]: float(r["peak"]) for r in refs}
        if len(refs) != 4 or set(peaks) != {"muon", "adamw", "fro", "nag"}:
            raise ValueError(f"Incomplete paired records for seed {seed}")
        if len({r["threads"] for r in refs}) != 1:
            raise ValueError(f"Inconsistent thread counts for seed {seed}")
        e.setup(int(refs[0]["threads"]))
        torch.manual_seed(seed)
        model = e.Model(vocab)
        starts = e.sample_starts(train, seed)
        hashes = e.data_hash(model.parameters()), e.data_hash([starts])
        if any((r["init_hash"], r["batches_hash"]) != hashes for r in refs):
            raise ValueError(f"Initialization or batch mismatch for seed {seed}")
        batch = train[starts[0, :, None] + torch.arange(e.LENGTH + 1)]
        logits = model(batch[:, :-1])
        F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1)).backward()
        for j, p in enumerate(model.groups()[0]):
            role = ("qkv", "proj", "up", "down")[j % 4]
            rows.append(dict(seed=seed, block=j // 4 + 1, role=role, **measure(p.grad, peaks)))
    out.mkdir(parents=True, exist_ok=True)
    e.export_csv(out / "initial_direction.csv", rows)
    print(f"{len(rows)} matrices, first-step medians")
    for key in list(rows[0])[3:]:
        print(f"{key}: {median(r[key] for r in rows):.8f}")
