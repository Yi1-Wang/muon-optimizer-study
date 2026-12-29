"""Read-only consistency checks and summaries. No training or network needed."""

from __future__ import annotations

import cmath
import csv
import json
import statistics as stats
from collections import defaultdict
from itertools import pairwise, product
from math import exp, isclose, log, sqrt

NAMES = ["muon", "adamw", "fro", "nag"]
SHAPES = {"qkv": (288, 96), "proj": (96, 96), "up": (384, 96), "down": (96, 384)}


def rows(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, message, tol=1e-11):
    check(isclose(float(x), float(y), abs_tol=tol, rel_tol=tol), f"{message}: {x} vs. {y}")


def group(records, *keys):
    by_key = defaultdict(list)
    for row in records:
        by_key[tuple(row[k] for k in keys)].append(row)
    return by_key


def numbers(records, field):
    return [float(x[field]) for x in records]


def format_sample(x):
    return f"{stats.mean(x):.7f} +/- {stats.stdev(x):.7f}"


def table_one(columns, table, noisy_raw):
    """Restrict both the reported means and the direction bounds to Table 1."""
    budgets = (256, 1024, 4096, 16384)
    print("Table 1: T | NS5 | SVD | stochastic scheduled | stochastic fixed")
    for t in budgets:
        print(f"{t:5d}", *(f"{column[t]:.5f}" for column in columns))
    runs = [r for r in table if r["method"] == "ns5" and r["schedule"] == "budget"]
    subset = [r for r in runs + noisy_raw if int(r["T"]) in budgets]
    check(len(subset) == 4 * (1 + 2 * 16), "Table 1 NS5 runs")
    print(
        f"Table 1, {len(subset)} NS5 runs: "
        f"min_h_align={min(numbers(subset, 'min_h_align')):.5f}, "
        f"max_fro={max(numbers(subset, 'max_fro')):.5f}"
    )


def matrix(base):
    table = rows(base / "matrix_summary.csv")
    noisy = rows(base / "stochastic_summary.csv")
    noisy_raw = rows(base / "stochastic_seeds.csv")
    trace = rows(base / "matrix_trace.csv")
    check(
        (len(table), len(noisy), len(noisy_raw), len(trace)) == (20, 14, 224, 16385),
        "matrix data sizes",
    )
    budgets = [2**k for k in range(8, 17)]
    noisy_budgets = [2**k for k in range(8, 15)]
    extra = {(r["method"], r["schedule"], int(r["T"])) for r in table if r["schedule"] != "budget"}
    check(extra == {("ns5", "fixed", 16384), ("ns5", "decay", 16384)}, "step schedules")
    check(numbers(trace, "t") == list(range(16385)), "matrix trace order")
    columns = []
    for name, key, obj in [
        ("ns5", "method", table),
        ("svd", "method", table),
        ("scheduled", "mode", noisy),
        ("fixed", "mode", noisy),
    ]:
        sub = [r for r in obj if r[key] == name and r.get("schedule", "budget") == "budget"]
        ts = [int(r["T"]) for r in sub]
        check(ts == (budgets if key == "method" else noisy_budgets), f"{name} budgets")
        means = numbers(sub, "grad_mean")
        columns.append(dict(zip(ts, means, strict=True)))
        slope, _bias = stats.linear_regression(list(map(log, ts)), list(map(log, means)))
        print(
            f"{name:10s}  T {int(min(ts)):>5}..{int(max(ts)):>5}  slope {slope:.8f}   last mean {means[-1]:.9f}"
        )
        if key == "method":
            for r in sub:
                close(r["eta_first"], 0.25 / sqrt(int(r["T"])), "budget step size")
                close(r["eta_last"], r["eta_first"], "constant step size")
                close(r["sqrtT_mean"], sqrt(int(r["T"])) * float(r["grad_mean"]), "scaled mean")
                check(float(r["grad_mean"]) <= float(r["mean_bound"]), "mean bound")
                check(float(r["max_abs_identity_error"]) < 2e-12, "quadratic identity")
                check(
                    float(r["min_h_align"]) >= (0.68 if name == "ns5" else 1) - 1e-12, "alignment"
                )
                check(
                    float(r["max_fro"]) <= (4.84 if name == "ns5" else 4) + 1e-12, "Frobenius cap"
                )
    for r in table:
        if int(r["T"]) != 16384:
            continue
        column = r["method"] + "_" + r["schedule"]
        gs = numbers(trace, column + "_grad")
        close(stats.mean(gs[:-1]), r["grad_mean"], "deterministic mean")
        close(stats.mean(gs[-1025:-1]), r["tail_mean"], "last 1024 pre-update norms")
        close(gs[-1], r["grad_end"], "last point")
        close(trace[-1][column + "_f"], r["f_end"], "final objective")
        print(f"{column:12s}  last 1024 {stats.mean(gs[-1025:-1]):.9f}")
    for run in group(noisy_raw, "mode", "seed").values():
        check(numbers(run, "T") == noisy_budgets, "stochastic run budgets")
    for r in noisy:
        part = [x for x in noisy_raw if (x["T"], x["mode"]) == (r["T"], r["mode"])]
        check(
            len(part) == int(r["n_seeds"]) == 16
            and {int(x["seed"]) for x in part} == set(range(10001, 10017)),
            "noise pairs",
        )
        close(r["sigma"], 0.1, "noise scale")
        for x in part:
            for field in ("beta", "eta", "sigma"):
                close(x[field], r[field], f"stochastic {field}")
            check(float(x["min_h_align"]) >= 0.68 - 1e-12, "stochastic alignment")
            check(0 <= float(x["max_fro"]) <= 4.84 + 1e-12, "stochastic Frobenius cap")
        for m in ["grad_mean", "tail_mean", "drift_rms", "filtered_noise_rms", "noise_rms"]:
            close(r[m], stats.mean(numbers(part, m)), m)
            close(r[m + "_sd"], stats.stdev(numbers(part, m)), m + "_sd")
        pooled = sqrt(stats.mean(x**2 for x in numbers(part, "filtered_noise_rms")))
        close(pooled, r["noise_filtered_pooled_rms"], "pooled RMS")
        beta = float(r["beta"])
        T = int(r["T"])
        # Sum squared unnormalized weights incrementally, then correct for M_{-1}=0.
        ss, total = (1 - beta**2) ** 2, 0.0
        for t in range(T):
            if t:
                ss += ((1 - beta) * beta ** (t + 1)) ** 2
            total += ss / (1 - beta ** (t + 2)) ** 2
        close(float(r["sigma"]) * sqrt(total / T), r["noise_predicted_rms"], "noise RMS")
    discrepancy = max(
        abs(float(r["noise_filtered_pooled_rms"]) / float(r["noise_predicted_rms"]) - 1)
        for r in noisy
    )
    print("Largest relative noise RMS error (%)", 100 * discrepancy)
    pairs = group(noisy_raw, "T", "seed")
    check(len(pairs) == 7 * 16, "paired budgets and seeds")
    wins = defaultdict(int)
    for (T, _seed), pair in pairs.items():
        per_mode = {rec["mode"]: rec for rec in pair}
        fixed, scheduled = per_mode["fixed"], per_mode["scheduled"]
        close(fixed["noise_rms"], scheduled["noise_rms"], "paired noise norm")
        close(fixed["eta"], scheduled["eta"], "paired step")
        close(fixed["eta"], 0.25 * int(T) ** (-0.75), "scheduled step")
        close(fixed["beta"], 0.9, "fixed momentum")
        close(scheduled["beta"], 1 - 1 / sqrt(int(T)), "scheduled momentum")
        wins[T] += float(fixed["grad_mean"]) < float(scheduled["grad_mean"])
    print("Fixed beta: number of lower mean gradient norms at each T", dict(wins))
    table_one(columns, table, noisy_raw)
    print("Matrix data consistent.")


def cycle_amplitude(beta, omega):
    """Solve for a positive symmetric two-cycle amplitude in units of eps."""
    kappa = (1 - beta) * (1 + 2 * beta) / (1 + beta)

    def residual(x):
        z = kappa * x / (1 + kappa * x)
        for _ in range(5):
            z = z * (3.4445 + z * z * (-4.775 + 2.0315 * z * z))
        return omega * z / 3.4445**5 - 2 * x

    lo, hi = 1e-12, 1.0
    check(residual(lo) > 0 > residual(hi), "two-cycle bracket")
    for _ in range(75):
        mid = (lo + hi) / 2
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def stabilized(base):
    data = rows(base / "stabilized_trace.csv")
    runs = group(data, "beta", "omega")
    cases = {
        (0.0, 0.1),
        (0.0, 1.8),
        (0.0, 2.0),
        (0.0, 2.1),
        (0.9, 0.1),
        (0.9, 13.0),
        (0.9, 95 / 7),
        (0.9, 14.0),
    }
    check({(float(b), float(w)) for b, w in runs} == cases, "stabilized runs")
    eps = 1e-7
    for (b, w), run in runs.items():
        beta, omega = float(b), float(w)
        eta = eps * omega / 3.4445**5
        trace = 1 + beta - omega * (1 - beta**2)
        det = beta * (1 - omega * (1 - beta))
        root = cmath.sqrt(trace * trace - 4 * det)
        rho = max(abs(trace + root), abs(trace - root)) / 2
        check(numbers(run, "t") == list(range(513)), "stabilized step order")
        close(float(run[0]["w"]) / eps, 1e-4, "initial value", 1e-15)
        check(float(run[0]["m_prev"]) == 0.0, "initial momentum")
        for t, r in enumerate(run):
            close(r["rho"], rho, "Jacobian spectral radius")
            close(float(r["eta"]) / eta, 1, "fixed step")
            check(float(r["eps"]) == eps, "normalization parameter")
            x, m = float(r["w"]), float(r["m_prev"])
            check(
                isclose(abs(x) / eps, float(r["abs_w_over_eps"]), rel_tol=1e-14),
                "normalized gradient",
            )
            if t == 512:
                break
            next_m = (1 - beta) * x + beta * m
            h = (1 - beta**2) * x + beta**2 * m
            d = h / (abs(h) + eps)
            for _ in range(5):
                d = 3.4445 * d - 4.775 * d**3 + 2.0315 * d**5
            scale = max(abs(x), abs(m), abs(eta * d))
            for key, expected in [("m_prev", next_m), ("w", x - eta * d)]:
                check(abs(float(run[t + 1][key]) - expected) <= 1e-12 * scale, key)
        print(f"beta={beta:g}  omega={omega:g}  rho={rho:.7f}  |w_512|/eps={abs(x) / eps:.8g}")
        if rho > 1 + 1e-12:
            amplitude = cycle_amplitude(beta, omega)
            tail = numbers(run[-32:], "w")
            check(all(x * y < 0 for x, y in pairwise(tail)), "alternating signs")
            for value in tail:
                close(abs(value) / eps, amplitude, "two-cycle amplitude", 1e-12)
            print("    symmetric cycle amplitude / eps", amplitude)
    print("Positive-stabilizer data consistent.")


def paired_streams(records):
    """Require the same initialization and batches only within a paired group."""
    groups = group(records, "seed")
    for field in ("init_hash", "batches_hash"):
        seen = set()
        for part in groups.values():
            value = part[0][field]
            check(value and all(r[field] == value for r in part), f"paired {field}")
            check(value not in seen, f"reused {field}")
            seen.add(value)


def language(base, do_timing):
    tune = rows(base / "tune.csv")
    paired = rows(base / "paired.csv")
    curves = rows(base / "curves.csv")
    selected = json.loads((base / "selected.json").read_text(encoding="utf-8"))
    check((len(tune), len(paired), len(curves)) == (56, 32, 800), "language data sizes")
    check(not any(r["test_ce"] or r["test_acc"] for r in tune), "test used during tuning")
    seeds = sorted({r["seed"] for r in paired}, key=int)
    dev = {r["seed"] for r in tune}
    check(len(dev) == 2 and len(seeds) == 8 and dev.isdisjoint(seeds), "disjoint seeds")
    paired_streams(tune + paired)
    for subset in (tune, paired):
        check(
            all(
                (r["n_param"], r["n_hidden"], r["steps"]) == ("240768", "221184", "1200")
                for r in subset
            ),
            "model or step budget",
        )
    runs = group(curves, "method", "seed")
    result = {}
    for key in NAMES:
        values = group([r for r in tune if r["method"] == key], "peak")
        check(
            len(values) == 7
            and all(len(v) == 2 and {r["seed"] for r in v} == dev for v in values.values()),
            "LR grid",
        )
        scores = {float(k[0]): stats.mean(numbers(v, "val_ce")) for k, v in values.items()}
        best = min(scores, key=scores.get)
        close(best, selected[key], "validation choice")
        test = sorted([r for r in paired if r["method"] == key], key=lambda x: int(x["seed"]))
        check([r["seed"] for r in test] == seeds, "paired seeds")
        result[key] = test
        for r in test:
            close(r["peak"], best, "test learning rate")
            trajectory = runs[key, r["seed"]]
            check(numbers(trajectory, "step") == list(range(0, 1201, 50)), "checkpoints")
            initial = runs[NAMES[0], r["seed"]][0]
            for field in ("val_ce", "val_acc"):
                close(trajectory[0][field], initial[field], f"initial {field}", 1e-6)
            close(trajectory[-1]["val_ce"], r["val_ce"], "final validation")
            close(trajectory[-1]["val_acc"], r["val_acc"], "validation accuracy")
            for metric in ("val_acc", "test_acc"):
                n_correct = float(r[metric]) * 55744
                close(n_correct, round(n_correct), "number of correct predictions")
        ces = numbers(test, "test_ce")
        print(f"{key:6s}  peak {best:.6f}  tuning {scores[best]:.6f}")
        print(
            " " * 7,
            "validation",
            format_sample(numbers(test, "val_ce")),
            " test",
            format_sample(ces),
        )
        print(
            " " * 7,
            "PPL",
            format_sample([exp(x) for x in ces]),
            " acc (%)",
            format_sample([100 * x for x in numbers(test, "test_acc")]),
        )
    m = numbers(result["muon"], "test_ce")
    a = numbers(result["adamw"], "test_ce")
    diff = [x - y for x, y in zip(a, m, strict=True)]
    print("Paired AdamW - Muon CE", format_sample(diff), "range", min(diff), max(diff))
    print("PPL reduction (%)", 100 * (1 - stats.mean(map(exp, m)) / stats.mean(map(exp, a))))
    print(
        "Accuracy change (pp)",
        100
        * (
            stats.mean(numbers(result["muon"], "test_acc"))
            - stats.mean(numbers(result["adamw"], "test_acc"))
        ),
    )
    print("Language data consistent.")
    if do_timing:
        timing(base, paired, runs)


def timing(base, paired, curves):
    data = rows(base / "timing.csv")
    spectra = rows(base / "spectra.csv")
    raw = rows(base / "step_times.csv")
    sub = group(raw, "method", "seed")
    check((len(data), len(spectra), len(raw)) == (32, 192, 38400), "timing sizes")
    reference = {(r["method"], r["seed"]): r for r in paired}
    measured = {(r["method"], r["seed"]) for r in data}
    check(len(measured) == len(data) and measured == set(reference) == set(sub), "timing pairs")
    for part in group(data, "seed").values():
        check(sorted(numbers(part, "position")) == [1, 2, 3, 4], "timing order within group")
        start = [float(sub[r["method"], r["seed"]][0]["train_ce"]) for r in part]
        check(max(start) - min(start) <= 1e-6, "first batch loss")
    for r in data:
        k, s = r["method"], r["seed"]
        run = sub[k, s]
        check(numbers(run, "k") == list(range(1, 1201)), "timed step order")
        pair = reference[k, s]
        for attr in ["peak", "init_hash", "batches_hash", "threads"]:
            check(r[attr] == pair[attr], attr)
        close(stats.mean(numbers(run[:50], "train_ce")), r["first50_ce"], "first50_ce")
        warm = int(r["warmup"])
        check(warm == 60 and int(r["timed"]) == 1140, "time window")
        total = numbers(run, "total_ns")
        update = numbers(run, "optimizer_ns")
        check(all(0 < u < t for t, u in zip(total, update, strict=True)), "invalid duration")
        close(stats.mean(total[warm:]) / 1e6, r["step_ms"], "step time")
        close(stats.mean(update[warm:]) / 1e6, r["update_ms"], "optimizer time")
        close(sum(total) / 1e9, r["train_s"], "training duration")
        first = None
        for t in curves[k, s][1:]:
            step = int(t["step"])
            close(
                stats.mean(numbers(run[step - 50 : step], "train_ce")),
                t["recent_train_ce"],
                "training replay",
                1.0e-6,
            )
            if first is None and float(t["val_ce"]) < 2.0:
                first = step
        if first is not None:
            close(first, r["step_below_2"], "step threshold")
            close(sum(total[:first]) / 1e9, r["train_s_below_2"], "time threshold")
        else:
            check(not r["step_below_2"] and not r["train_s_below_2"], "unreached threshold")
    for method in NAMES:
        part = [r for r in data if r["method"] == method]
        check(sorted(numbers(part, "position")) == [1, 1, 2, 2, 3, 3, 4, 4], "order balance")
        hits = [r for r in part if r["step_below_2"]]
        print(
            method,
            "median",
            [
                (f, round(stats.median(numbers(part, f)), 6))
                for f in ("step_ms", "update_ms", "train_s")
            ],
        )
        print(
            "   threshold reached",
            len(hits),
            "/ 8",
            [(f, stats.median(numbers(hits, f))) for f in ("step_below_2", "train_s_below_2")]
            if len(hits) == 8
            else "",
        )
    ids = {r["seed"] for r in paired}
    observed = {(r["seed"], r["k"], r["block"], r["role"]) for r in spectra}
    check(observed == set(product(ids, ("1", "60", "1200"), ("1", "2"), SHAPES)), "spectral grid")
    for p in spectra:
        check((int(p["rows"]), int(p["cols"])) == SHAPES[p["role"]], "layer shape")
        for prefix in ("h", "ns"):
            close(
                (float(p[prefix + "_fro"]) / float(p[prefix + "_op"])) ** 2,
                p[prefix + "_rank"],
                "stable rank",
            )
    for k in [1, 60, 1200]:
        part = [r for r in spectra if int(r["k"]) == k]
        check(len(part) == 64, "spectral records")
        print(
            f"step {k} median stable ranks",
            *[stats.median(numbers(part, f)) for f in ("h_rank", "ns_rank")],
        )
        if k == 1:
            # At initialization, gradients and H are shared with Fro within a seed.
            scale = float(next(x["peak"] for x in paired if x["method"] == "muon")) / float(
                next(x["peak"] for x in paired if x["method"] == "fro")
            )
            ratios = [
                scale
                * float(x["ns_fro"])
                * (1 + 1e-7 / float(x["h_fro"]))
                / sqrt(min(int(x["rows"]), int(x["cols"])))
                for x in part
            ]
            print("First-step Muon/Fro median norm ratio without shrinkage", stats.median(ratios))
    print("Timing and spectra consistent.")
