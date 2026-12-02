"""Regression coverage for the native Windows R worker and CPU references."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner_impl"))
from portable import fit_environment


class WorkerEnvironmentTests(unittest.TestCase):
    def test_pinned_cli_can_read_the_architecture_at_r_shutdown(self):
        with patch.dict(os.environ, {"PROCESSOR_ARCHITECTURE": "AMD64"}, clear=True):
            for library in ("pcalg", "bnlearn-r"):
                with self.subTest(library=library):
                    env = fit_environment(Path("study"), library, 0)
                    self.assertEqual(env["PROCESSOR_ARCHITECTURE"], "AMD64")

    def test_gpu_allocation_is_visible_to_both_cuda_workers(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}, clear=True):
            self.assertEqual(fit_environment(Path("study"), "whydra-cuda", 0)["CUDA_VISIBLE_DEVICES"], "1")
            self.assertEqual(fit_environment(Path("study"), "andrey-cuda", 0)["CUDA_VISIBLE_DEVICES"], "1")
            self.assertEqual(fit_environment(Path("study"), "andrey", 0)["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(fit_environment(Path("study"), "gcastle", 0)["CUDA_VISIBLE_DEVICES"], "")


if __name__ == "__main__":
    unittest.main()
