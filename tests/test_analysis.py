"""Check that the offline summaries reject inconsistent records."""

import csv
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from muon_study.analysis import controls, metrics
from muon_study.paths import LM_RESULTS, MATRIX_RESULTS


def altered(module, filename, change):
    """Change one CSV in memory, leaving all measurements on disk intact."""
    read = module.rows

    def load(path):
        data = read(path)
        if path.name == filename:
            change(data)
        return data

    return patch.object(module, "rows", load)


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paired = metrics.rows(LM_RESULTS / "paired.csv")
        cls.curves = metrics.group(metrics.rows(LM_RESULTS / "curves.csv"), "method", "seed")

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_matrix_budgets(self):
        for file, reason in (
            ("matrix_summary.csv", "ns5 budgets"),
            ("stochastic_summary.csv", "scheduled budgets"),
            ("stochastic_seeds.csv", "stochastic run budgets"),
        ):
            with (
                self.subTest(file=file),
                altered(metrics, file, lambda data: data[0].update(T="512")),
                self.assertRaisesRegex(ValueError, reason),
            ):
                metrics.matrix(MATRIX_RESULTS)

    def test_first_step_share(self):
        ids = {r["seed"] for r in self.paired}
        with (LM_RESULTS / "lengths.csv").open(encoding="utf-8", newline="") as f:
            starts = [r for r in csv.DictReader(f) if r["k"] == "1"]
        lengths = controls.index(starts, "seed", "donor", "k")
        with (
            altered(controls, "initial_direction.csv", lambda data: data[0].update(e1_muon="0.77")),
            self.assertRaisesRegex(ValueError, "Muon leading share"),
        ):
            controls.first_step(LM_RESULTS, ids, lengths)

    def test_paired_streams(self):
        for field in ("init_hash", "batches_hash"):
            with self.subTest(field=field):
                pair = [dict(r) for r in self.paired]
                pair[0][field] = "other"
                with self.assertRaisesRegex(ValueError, f"paired {field}"):
                    metrics.paired_streams(pair)
                for r in pair:
                    r[field] = "reused"
                with self.assertRaisesRegex(ValueError, f"reused {field}"):
                    metrics.paired_streams(pair)

    def test_paired_losses_before_first_update(self):
        with (
            altered(metrics, "curves.csv", lambda data: data[0].update(val_ce="1.5")),
            self.assertRaisesRegex(ValueError, "initial val_ce"),
        ):
            metrics.language(LM_RESULTS, do_timing=False)
        with (
            altered(metrics, "step_times.csv", lambda data: data[0].update(train_ce="1.5")),
            self.assertRaisesRegex(ValueError, "first batch loss"),
        ):
            metrics.timing(LM_RESULTS, self.paired, self.curves)

    def test_duplicate_timing(self):
        def duplicate(data):
            # The balance of methods and execution positions still looks right.
            data[16] = data[0].copy()

        with (
            altered(metrics, "timing.csv", duplicate),
            self.assertRaisesRegex(ValueError, "timing pairs"),
        ):
            metrics.timing(LM_RESULTS, self.paired, self.curves)

    def test_strict_validation_thresholds(self):
        def on_boundary(data):
            for row in data:
                if row["seed"] == "101" and row["method"] == "muon":
                    step = int(row["step"])
                    row["val_ce"] = "3.0" if step <= 50 else "2.0"

        with altered(controls, "curves.csv", on_boundary), redirect_stdout(io.StringIO()) as out:
            controls.timing(LM_RESULTS, ["101"])
        summary = out.getvalue()
        self.assertIn("Validation CE < 3.0, both methods: 1/1", summary)
        self.assertIn("Muon: steps [100]", summary)
        self.assertIn("Validation CE < 2.0, both methods: 0/1", summary)

    def test_replay_positions(self):
        def swap(data):
            # Swapping two positions for one method preserves its overall balance.
            a, b = (r for r in data[:8] if r["method"] == "muon")
            a["position"], b["position"] = b["position"], a["position"]

        with (
            altered(metrics, "timing.csv", swap),
            self.assertRaisesRegex(ValueError, "timing order within group"),
        ):
            metrics.timing(LM_RESULTS, self.paired, self.curves)

    def test_replay_metadata(self):
        for field in ("first50_ce", "threads"):
            with (
                self.subTest(field=field),
                altered(metrics, "timing.csv", lambda data, key=field: data[0].update({key: "-1"})),
                self.assertRaisesRegex(ValueError, field),
            ):
                metrics.timing(LM_RESULTS, self.paired, self.curves)

    def test_matching_thread_counts(self):
        def set_threads(data):
            for row in data:
                row["threads"] = "4"

        paired = [dict(r) for r in self.paired]
        set_threads(paired)
        with altered(metrics, "timing.csv", set_threads):
            metrics.timing(LM_RESULTS, paired, self.curves)

    def test_duplicate_spectrum(self):
        with (
            altered(metrics, "spectra.csv", lambda data: data[1].update(data[0])),
            self.assertRaisesRegex(ValueError, "spectral grid"),
        ):
            metrics.timing(LM_RESULTS, self.paired, self.curves)


if __name__ == "__main__":
    unittest.main()
