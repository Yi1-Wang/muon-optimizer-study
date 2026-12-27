"""Locate the source checkout and isolate each CPU PyTorch test."""

import sys
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from muon_study.lm import experiment


@unittest.skipIf(torch is None, "PyTorch is required for language model tests")
class TorchCase(unittest.TestCase):
    """Restore the caller's CPU RNG, dtype, threads and determinism settings."""

    threads = 1
    precision = "float64"

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        torch.set_default_dtype(getattr(torch, self.precision))
        experiment.setup(self.threads)
