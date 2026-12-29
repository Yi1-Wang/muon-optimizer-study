"""Recompute the directional controls and quadratic identities offline."""

from collections import defaultdict
from itertools import product
from math import isfinite, sqrt
from statistics import mean, median, stdev

from .metrics import SHAPES, check, close, format_sample, group, numbers, paired_streams, rows

METHODS = ("muon", "adamw", "fro", "nag")
DIRECTIONS = ("muon", "adamw", "h")
NATIVE = dict(zip(METHODS, ("muon", "adamw", "h", "h"), strict=True))
LAYERS = {f"b{i}_{role}": dims for i in (1, 2) for role, dims in SHAPES.items()}


def index(records, *fields):
    result = {tuple(r[x] for x in fields): r for r in records}
    check(len(result) == len(records), f"duplicate key in {fields}")
    return result


def quadratic(path):
    t = 16384
    ref = {
        r["method"]: r
        for r in rows(path / "matrix_summary.csv")
        if int(r["T"]) == t and r["schedule"] == "budget"
    }
    terms = rows(path / "descent_terms.csv")
    check(sorted(r["method"] for r in terms) == ["ns5", "svd"], "descent terms")
    for r in terms:
        x = ref[r["method"]]
        check(int(r["T"]) == t, "step count")
        eta = float(x["eta_first"])
        close(r["eta"], eta, "step size")
        p, q = float(r["projection"]), float(r["mean_q"])
        f0, f1 = float(x["f_init"]), float(x["f_end"])
        drop, curvature = (f0 - f1) / (eta * t * p), eta * q / (2 * p)
        close(drop, r["grad_drop_term"], "endpoints")
        close(curvature, r["grad_curvature_term"], "curvature")
        close(drop + curvature, x["grad_mean"], "mean gradient norm")
        close(drop + curvature, r["grad_mean"], "replayed gradient norm")
        close(eta * p * float(x["grad_mean"]), r["mean_linear_drop"], "linear term")
        close(eta**2 * q / 2, r["mean_quadratic_cost"], "quadratic term")
        if r["method"] == "svd":
            close(q, sum(10 ** (-2 * k / 15) for k in range(16)), "trace")
        print(f"{r['method']:5} p={p:.8f}, q={q:.8f}, mean norm={drop:.9f}+{curvature:.9f}")
    noise = [r for r in rows(path / "stochastic_seeds.csv") if int(r["T"]) == t]
    bounds = rows(path / "descent_bounds.csv")
    check(sorted(r["mode"] for r in bounds) == ["fixed", "scheduled"], "noise bounds")
    for r in bounds:
        sample = [x for x in noise if x["mode"] == r["mode"]]
        check(
            int(r["T"]) == t and len({x["seed"] for x in sample}) == len(sample) == 16,
            "noise records",
        )
        eta = float(r["eta"])
        check(all(float(x["eta"]) == eta for x in sample), "stochastic step size")
        z, lag = [mean(numbers(sample, key)) for key in ("filtered_noise_rms", "drift_rms")]
        grad = mean(numbers(sample, "grad_mean"))
        lower = (f0 - mean(numbers(sample, "f_end"))) / (t * eta * grad)
        upper = lower + eta * (1.21**2 * 16) / (2 * grad)
        close(r["projection_lower"], lower, "projection lower bound")
        close(r["projection_upper"], upper, "projection upper bound")
        close(r["error_rms_lower"], abs(z - lag), "RMS lower bound")
        close(r["error_rms_upper"], z + lag, "RMS upper bound")
        print(
            f"{r['mode']:9} error in [{abs(z - lag):.7f}, {z + lag:.7f}], "
            f"projection in [{lower:.7f}, {upper:.7f}]"
        )


def first_step(path, ids, lengths):
    data = rows(path / "initial_direction.csv")
    spec = index(
        [r for r in rows(path / "spectra.csv") if int(r["k"]) == 1], "seed", "block", "role"
    )
    obs = index(data, "seed", "block", "role")
    check(set(obs) == set(spec) == set(product(ids, ("1", "2"), SHAPES)), "first-step coverage")
    for key, r in obs.items():
        x = spec[key]
        check(all(0 <= float(r["e1_" + tag]) <= 1 for tag in METHODS), "share out of range")
        close(r["e1_fro"], r["e1_nag"], "collinear directions", 1e-7)
        close(r["e1_fro"], 1 / float(x["h_rank"]), "leading share", 2e-6)
        # Follow the leading singular vector of H, even if it is no longer
        # the leading direction after the nonmonotone quintic transform.
        s = float(x["h_op"]) / (float(x["h_fro"]) + 1e-7)
        for _ in range(5):
            s = 3.4445 * s - 4.775 * s**3 + 2.0315 * s**5
        close(r["e1_muon"], (s / float(x["ns_fro"])) ** 2, "Muon leading share", 2e-6)
        layer = f"b{key[1]}_{key[2]}"
        check((int(x["rows"]), int(x["cols"])) == SHAPES[key[2]], "layer shape")
        ratio = float(lengths[key[0], "muon", "1"][layer]) / float(
            lengths[key[0], "fro", "1"][layer]
        )
        close(r["muon_to_fro_fro"], ratio, "first-step length ratio", 2e-6)
        relative = sqrt(float(x["h_rank"]) / float(x["ns_rank"]))
        close(r["muon_to_fro_op"], ratio * relative, "first-step spectral ratio", 3e-6)
    for field in list(data[0])[3:]:
        print(f"First step, median {field}: {median(numbers(data, field)):.9f}")
    reduced = sum(float(r["e1_muon"]) < float(r["e1_fro"]) for r in data)
    print(f"First step, lower leading share for Muon than Fro: {reduced}/{len(obs)}")
    hits = sum(float(r["muon_to_fro_op"]) < 1 < float(r["muon_to_fro_fro"]) for r in data)
    print(f"Larger Frobenius norm but smaller spectral norm: {hits}/{len(obs)}")


def controls(path, ids, paired):
    lengths = index(rows(path / "lengths.csv"), "seed", "donor", "k")
    check(set(lengths) == set(product(ids, METHODS, map(str, range(1, 1201)))), "length grid")
    for row in lengths.values():
        check(set(row) == set(LAYERS) | {"seed", "donor", "k"}, "matrix labels")
        check(all(0 < float(row[k]) < float("inf") for k in LAYERS), "invalid length")
    first_step(path, ids, lengths)
    for donor in METHODS:
        ratios = []
        for s, k in product(ids, range(1, 1201)):
            trace = lengths[s, donor, str(k)]
            values = [float(trace[key]) / sqrt(m) for key, (m, _) in LAYERS.items()]
            ratios.append(max(values) / min(values))
        print(
            f"{donor:5} median max/min length per sqrt(rows), {len(ratios)} steps: "
            f"{median(ratios):.7f}"
        )
    data = rows(path / "matched.csv")
    tab = index(data, "seed", "donor", "direction")
    check(set(tab) == set(product(ids, METHODS, DIRECTIONS)), "incomplete matched grid")
    check(not any(k.startswith("test") for k in data[0]), "validation only")
    originals = 0
    for (s, donor, direction), row in tab.items():
        ref = paired[s, donor]
        native = direction == NATIVE[donor]
        check(int(row["original"]) == int(native), "original flag")
        check(int(row["steps"]) == int(ref["steps"]) == 1200, "steps")
        for key in ("init_hash", "batches_hash"):
            check(row[key] == ref[key], key)
        check(isfinite(float(row["val_ce"])) and float(row["val_ce"]) >= 0, "loss")
        check(0 <= float(row["val_acc"]) <= 1, "accuracy")
        check(0 <= float(row["max_rel_norm_error"]) < 1e-3, "length mismatch")
        if native:
            originals += 1
            for key in ("val_ce", "val_acc"):
                check(abs(float(row[key]) - float(ref[key])) <= 1e-6, "baseline replay")
    print(
        f"{originals} baseline replays, {len(data) - originals} transfers; "
        f"{len(lengths) * len(LAYERS)} recorded lengths, "
        f"max relative error {max(numbers(data, 'max_rel_norm_error')):.8g}"
    )
    transfers = [tab[s, donor, "muon"] for s in ids for donor in ("fro", "adamw")]
    print(
        f"Table 3, {len(transfers)} transfers to Muon: "
        f"max relative error {max(numbers(transfers, 'max_rel_norm_error')):.8g}"
    )
    for d in DIRECTIONS:
        diff = [float(tab[s, "nag", d]["val_ce"]) - float(tab[s, "fro", d]["val_ce"]) for s in ids]
        print(
            f"{d:5} direction, NAG - Fro lengths: {format_sample(diff)}, "
            f"positive in {sum(x > 0 for x in diff)}/{len(ids)}"
        )
    for donor in METHODS:
        loss = {d: [float(tab[s, donor, d]["val_ce"]) for s in ids] for d in DIRECTIONS}
        cells = [f"{d}: {mean(v):.3f} +/- {stdev(v):.3f}" for d, v in loss.items()]
        print(f"{donor:5} lengths  " + "    ".join(cells))
        for d in ("adamw", "h"):
            diff = [a - b for a, b in zip(loss[d], loss["muon"], strict=True)]
            print(
                f"      {d} - muon: {format_sample(diff)}; "
                f"positive in {sum(x > 0 for x in diff)}/{len(ids)}"
            )


def timing(path, ids):
    trace = group(rows(path / "step_times.csv"), "seed", "method")
    curve = index(rows(path / "curves.csv"), "seed", "method", "step")
    gap = defaultdict(list)
    targets = {3.0: [], 2.0: []}
    contrasts = []

    def val(seed, method, k):
        return float(curve[seed, method, str(k)]["val_ce"])

    def elapsed(seed, method, k, field="total_ns"):
        return sum(int(x[field]) for x in trace[seed, method][:k])

    visits = range(50, 1201, 50)
    for s in ids:
        for method in ("muon", "adamw"):
            check(numbers(trace[s, method], "k") == list(range(1, 1201)), "timing order")
        for k in visits:
            gap[k].append(val(s, "adamw", k) - val(s, "muon", k))
        for level, reached in targets.items():
            km, ka = (
                next((k for k in visits if val(s, m, k) < level), None) for m in ("muon", "adamw")
            )
            if km is not None and ka is not None:
                reached.append((s, km, ka, elapsed(s, "muon", km), elapsed(s, "adamw", ka)))
    for level, reached in targets.items():
        print(f"Validation CE < {level:.1f}, both methods: {len(reached)}/{len(ids)}")
        if not reached:
            continue
        _, km, ka, tm, ta = zip(*reached, strict=True)
        for name, points, times, other in (("Muon", km, tm, ta), ("AdamW", ka, ta, tm)):
            steps = sorted(set(points))
            seconds = median(times) / 1e9
            wins = sum(x < y for x, y in zip(times, other, strict=True))
            print(
                f"    {name}: steps {steps}, median {seconds:.6f} s, faster in {wins}/{len(reached)}"
            )
    for s, km, ka, muon_ns, adam_ns in targets[2.0]:
        prefix = elapsed(s, "muon", km) - elapsed(s, "adamw", km)
        update = elapsed(s, "muon", km, "optimizer_ns") - elapsed(s, "adamw", km, "optimizer_ns")
        extra = elapsed(s, "adamw", ka) - elapsed(s, "adamw", km)
        net = adam_ns - muon_ns
        check(net == extra - prefix, "elapsed time decomposition")
        contrasts.append((ka - km, prefix / 1e9, update / 1e9, extra / 1e9, net / 1e9))
    peak = max(gap, key=lambda k: mean(gap[k]))
    print(f"Largest mean validation gap at step {peak}: {mean(gap[peak]):.7f}")
    print(f"Time difference at validation CE < 2.0: {len(contrasts)}/{len(ids)} pairs")
    labels = ("extra steps", "common prefix (s)", "optimizer part (s)", "extra (s)", "net (s)")
    for label, values in zip(labels, zip(*contrasts, strict=True), strict=False):
        print(f"{label}: mean {mean(values):.7f}, range [{min(values):.7f}, {max(values):.7f}]")


def verify(matrix_dir, lm_dir):
    quadratic(matrix_dir)
    pairs = index(rows(lm_dir / "paired.csv"), "seed", "method")
    ids = sorted({s for s, method in pairs})
    check(len(ids) == 8 and set(pairs) == set(product(ids, METHODS)), "baseline coverage")
    paired_streams(pairs.values())
    controls(lm_dir, ids, pairs)
    timing(lm_dir, ids)
