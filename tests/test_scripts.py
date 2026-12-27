"""Exercise command-line paths from outside the repository."""

import csv
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class ScriptTests(unittest.TestCase):
    def test_archived_results_need_only_the_standard_library(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("verify.py", "verify_controls.py"):
                with self.subTest(script=name):
                    subprocess.run(
                        [sys.executable, "-S", str(SCRIPTS / name)],
                        cwd=directory,
                        stdout=subprocess.DEVNULL,
                        check=True,
                    )
            self.assertEqual(list(Path(directory).iterdir()), [])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is required")
    def test_relative_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path("custom output") / "matrix"
            subprocess.run(
                [sys.executable, str(SCRIPTS / "run_stabilized.py"), "--out", str(target)],
                cwd=directory,
                stdout=subprocess.DEVNULL,
                check=True,
            )
            trace = Path(directory) / target / "stabilized_trace.csv"
            with trace.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8 * 513)
            self.assertEqual((rows[0]["t"], rows[-1]["t"]), ("0", "512"))


if __name__ == "__main__":
    unittest.main()
