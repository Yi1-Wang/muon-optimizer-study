"""Cross-check optimizer formulas using float64, synthetic gradients and SVD."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

if __package__:
    from ._torch_case import TorchCase, torch
else:
    from _torch_case import TorchCase, torch

if torch is not None:
    from muon_study.lm import experiment as exp
    from muon_study.lm import initial_direction


def independent_direction(h, key):
    m, n = h.size()
    if key == "muon":
        u, s, vt = torch.linalg.svd(h, full_matrices=False)
        s = s / ((s**2).sum().sqrt() + 1e-7)
        for _ in range(5):
            s = 3.4445 * s - 4.775 * s**3 + 2.0315 * s**5
        return (u @ torch.diag(s) @ vt) * math.sqrt(max(1, m / n))
    if key == "fro":
        return h * math.sqrt(m) / ((h**2).sum().sqrt() + 1e-7)
    raise ValueError


def calc_adam(mu, m2, g, k):
    b, c = exp.ADAM_BETAS
    mu.mul_(b).add_(g, alpha=1 - b)
    m2.mul_(c).add_(g * g, alpha=1 - c)
    return (mu / (1 - b**k)) / ((m2 / (1 - c**k)).sqrt() + 1e-8)


class LanguageModelTests(TorchCase):
    def test_missing_pair_data(self):
        for name in ("selected.json", "timing.csv", "lengths.csv", "matched.csv"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                (out / name).touch()
                with self.assertRaisesRegex(FileNotFoundError, "paired.csv"):
                    initial_direction.run(out)
                self.assertFalse((out / "initial_direction.csv").exists())

    def test_resume_rejects_mismatched_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            point = {"step": exp.UPDATES, "val_ce": 1.8, "val_acc": 0.46, "recent_train_ce": 1.6}
            meta = {
                "phase": "tune",
                "method": "muon",
                "peak": 0.03,
                "seed": 811,
                "steps": exp.UPDATES,
                "torch": str(torch.__version__),
                "threads": 2,
                "val_ce": 1.8,
                "val_acc": 0.46,
                "test_ce": None,
                "test_acc": None,
            }

            def validate(changes, curve):
                record = {"meta": {**meta, **changes}, "curve": curve}
                path.write_text(json.dumps(record), encoding="utf-8")
                exp.check_cached_run(path, "tune", "muon", 0.03, 811, 2)

            validate({}, [point])
            for changes in ({"threads": 1}, {"torch": "other"}, {"test_ce": 1.9}, {"val_ce": 0.0}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    validate(changes, [point])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                validate({}, [])
            with self.assertRaisesRegex(ValueError, "invalid training loss"):
                validate({}, [dict(point, recent_train_ce=float("nan"))])

    def test_paired_requires_selected_rates(self):
        from argparse import Namespace

        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(out=Path(directory))
            rates = {name: grid[0] for name, grid in exp.GRID.items()}
            for invalid in (None, {}, dict(rates, muon=-1), dict(rates, muon=float("nan"))):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "selected"):
                    exp.run("paired", args, invalid)
            self.assertFalse((args.out / "runs").exists())

    def test_learning_rate_and_splits(self):
        self.assertEqual((exp.UPDATES, exp.EVERY, exp.UPDATES % exp.EVERY), (1200, 50, 0))
        self.assertTrue(set(exp.PAIRED).isdisjoint(exp.TUNING))
        self.assertLess(abs(exp.schedule(1) - 1 / 60), 1e-14)
        self.assertEqual(exp.schedule(60), 1)
        self.assertLess(abs(exp.schedule(1200) - 0.1), 1e-14)
        self.assertTrue(all(0 < exp.schedule(k) <= 1 for k in range(1, 1201)))

    def test_prediction_and_updates(self):
        torch.default_generator.manual_seed(833)
        train, val, test, vocab = exp.load_data()
        self.assertEqual((len(train), len(val), len(test), vocab), (1003854, 55770, 55770, 65))
        model = exp.Model(vocab)
        hidden, aux = model.groups()
        self.assertEqual(len(hidden), 8)
        self.assertEqual(sum(p.numel() for p in hidden), 221184)
        self.assertEqual(sum(p.numel() for p in aux), 19584)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 240768)
        self.assertEqual((len(val) - 1) // 64 * 64, 55744)
        for seed in exp.TUNING + exp.PAIRED:
            starts = exp.sample_starts(train, seed)
            self.assertTrue(starts.min() >= 0 and starts.max() + exp.LENGTH < len(train))

        with torch.no_grad():
            tokens = torch.randint(vocab, (4, 64))
            pred = model(tokens)
            tokens[:, 32:] = torch.randint(vocab, (4, 32))
            pp = model(tokens)
            self.assertTrue(torch.equal(pred[:, :32], pp[:, :32]))
            short = val[: (65 * 64 + 13)]
            ce, acc = exp.evaluate(model, short)
            scores = model(short[: 65 * 64].reshape(65, 64)).reshape(-1, vocab)
            targets = short[1 : 65 * 64 + 1]
            gt = -scores.log_softmax(dim=-1)[torch.arange(len(targets)), targets].mean()
            self.assertLess(abs(gt.item() - ce), 1e-12)
            observed = (scores.argmax(-1) == targets).double().mean().item()
            self.assertLess(abs(observed - acc), 1e-12)

        # Keep the original order of random draws through all four optimizers.
        for key, grid in exp.GRID.items():
            with self.subTest(method=key):
                self.check_optimizer(model, key, grid[2])

    def check_optimizer(self, model, key, peak):
        model1 = copy.deepcopy(model)
        opt = exp.Update(model1, key, peak)
        hidd, a = model1.groups()
        h_ref = [p.detach().clone() for p in hidd]
        a_ref = [p.detach().clone() for p in a]
        asum = [torch.zeros_like(p) for p in a]
        avar = [torch.zeros_like(p) for p in a]
        moms = [torch.zeros_like(p) for p in hidd]
        sec = [torch.zeros_like(p) for p in hidd]
        if key == "nag":
            sgd = torch.optim.SGD(h_ref, lr=peak, momentum=0.9, nesterov=True, weight_decay=0.0)
        errors = []

        for k, sched in enumerate([1, 25, 60, 595, 1200], 1):
            s = exp.schedule(sched)
            for p in model1.parameters():
                p.grad = torch.randn_like(p) * 0.1
            for j, p in enumerate(a):
                a_ref[j].sub_(exp.AUX_LR * s * calc_adam(asum[j], avar[j], p.grad, k))
            for j, p in enumerate(hidd):
                g = p.grad
                h_ref[j].mul_(1 - exp.SHRINK * s)
                if key == "adamw":
                    direction = calc_adam(moms[j], sec[j], g, k)
                elif key == "nag":
                    h_ref[j].grad = g.clone()
                    continue
                else:
                    moms[j] = 0.9 * moms[j] + 0.1 * g
                    h = 0.1 * g + 0.9 * moms[j]
                    direction = independent_direction(h, key)
                h_ref[j].sub_(peak * s * direction)
            if key == "nag":
                sgd.param_groups[0]["lr"] = peak * s
                sgd.step()
            opt.step(s)
            errors.append(
                max(
                    (t.detach() - u).abs().max().item()
                    for t, u in zip(hidd + a, h_ref + a_ref, strict=True)
                )
            )
        self.assertLess(max(errors), 1e-12)


if __name__ == "__main__":
    unittest.main()
