"""Make the local package available when running scripts directly from a checkout."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from muon_study.paths import FIGURES, LM_RESULTS, LM_RUNS, MATRIX_RESULTS, MATRIX_RUNS

__all__ = [
    "FIGURES",
    "LM_RESULTS",
    "LM_RUNS",
    "MATRIX_RESULTS",
    "MATRIX_RUNS",
    "single_thread_blas",
]


def single_thread_blas():
    """Set thread limits before the numerical libraries are loaded."""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
