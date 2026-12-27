"""Default paths relative to this checkout, independent of the working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = ROOT / "data" / "tiny_shakespeare" / "input.txt"

# Published measurements are inputs. A new run must not replace them by default.
RESULTS = ROOT / "results"
MATRIX_RESULTS = RESULTS / "matrix"
LM_RESULTS = RESULTS / "lm"
FIGURES = RESULTS / "figures"

RERUN = RESULTS / "rerun"
MATRIX_RUNS = RERUN / "matrix"
LM_RUNS = RERUN / "lm"
