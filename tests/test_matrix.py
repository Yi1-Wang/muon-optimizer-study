"""Numerical and input consistency tests for the matrix experiments."""

import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from muon_study.matrix import descent
from muon_study.matrix.optimizers import ns5, ns5_batch, polar
from muon_study.paths import MATRIX_RESULTS


def singular_value_reference(h):
    u, s, vt = np.linalg.svd(h, full_matrices=False)
    s /= np.linalg.norm(s)
    for _ in range(5):
        s = 3.4445 * s - 4.775 * s**3 + 2.0315 * s**5
    return (u * s) @ vt


class DirectionTests(unittest.TestCase):
    def test_mixed_scales(self):
        h = np.array([[1.0, -2.0, 0.0], [2.0, 1.0, 1.0]])
        scales = np.array([[0.0, 1.0, -1.0, 1e-200], [1e200, 2.0**-530, 2.0**-1074, 2.0**1022]])
        batch = scales[..., None, None] * h
        expected = np.sign(scales)[..., None, None] * singular_value_reference(h)
        with np.errstate(all="raise"):
            actual = ns5_batch(batch)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(actual[0, 0], np.zeros_like(h))
            np.testing.assert_array_equal(actual[0, 1], ns5_batch(h[None])[0])
            for i in np.ndindex(scales.shape):
                np.testing.assert_allclose(ns5(batch[i]), expected[i], atol=1e-12, rtol=0)
                np.testing.assert_allclose(ns5(batch[i].T), expected[i].T, atol=1e-12, rtol=0)
                np.testing.assert_allclose(
                    polar(batch[i]), np.sign(scales[i]) * polar(h), atol=1e-12, rtol=0
                )

    def test_zero_and_rank_deficient_matrices(self):
        h = np.array([[3, 6, 0], [4, 8, 0]])
        zero = np.zeros_like(h)
        for op in (ns5, ns5_batch, polar):
            np.testing.assert_array_equal(op(zero), zero)
        np.testing.assert_allclose(polar(h), h / np.linalg.norm(h), atol=1e-12)
        np.testing.assert_allclose(ns5(h), singular_value_reference(h), atol=1e-12)
        # The leading singular value 2e308 is not representable in float64.
        np.testing.assert_allclose(polar(np.full((2, 2), 1e308)), 0.5, atol=1e-12)

    def test_nonfinite_input(self):
        for value in (np.nan, np.inf, -np.inf):
            h = np.array([[1.0, value]])
            for op in (ns5, polar):
                with self.subTest(op=op.__name__, value=value), self.assertRaises(ValueError):
                    op(h)
            with self.assertRaises(ValueError):
                ns5_batch(np.stack([np.ones_like(h), h]))


class DescentInputTests(unittest.TestCase):
    def test_source_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(descent.input_directory(out), MATRIX_RESULTS)
            for name in descent.INPUT_FILES:
                (out / name).touch()
            self.assertEqual(descent.input_directory(out), out)

    def test_partial_rerun_never_falls_back_or_writes_results(self):
        for name in descent.INPUT_FILES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / name).touch()
                with self.assertRaises(FileNotFoundError):
                    descent.analyze(out)
                self.assertEqual(list(out.iterdir()), [out / name])

    def test_inconsistent_data_leaves_previous_results_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in descent.INPUT_FILES:
                shutil.copyfile(MATRIX_RESULTS / name, out / name)
            raw = out / "stochastic_seeds.csv"
            raw.write_bytes(raw.read_bytes().splitlines(keepends=True)[0])
            previous = out / "descent_terms.csv"
            previous.write_text("previous result", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                descent.analyze(out)
            self.assertEqual(previous.read_text(encoding="utf-8"), "previous result")
            self.assertFalse((out / "descent_bounds.csv").exists())


if __name__ == "__main__":
    unittest.main()
