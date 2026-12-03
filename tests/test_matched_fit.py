"""Test the shared timer, fit failures and mode order without a GPU."""
from contextlib import contextmanager, redirect_stderr
import io
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runner_impl"))
from matched_timing import ordered_modes
from matched_fit import dispatch, measured


class FakeCUDA:
    current_device = lambda self: 0
    reset_peak_memory_stats = lambda self, device: None
    memory_allocated = lambda self, device: 2
    max_memory_allocated = lambda self, device: 8
    max_memory_reserved = lambda self, device: 16

    def __init__(self):
        self.events = []

    def synchronize(self, device):
        self.events.append("sync")


class FakeTorch:
    def __init__(self):
        self.cuda = FakeCUDA()

    def manual_seed(self, seed):
        self.cuda.events.append(("seed", seed))


@contextmanager
def observe():
    yield {"skeleton_gpu_search_tests": 2}


class MatchedFitTests(unittest.TestCase):
    def test_defensive_copy_new_fit_and_sync_then_record(self):
        torch = FakeTorch()
        data = np.ones((5, 2))
        def fit(owned, nodes, seed):
            torch.cuda.events.append("fit")
            owned[:] = 0
            return owned, nodes
        matrix, labels, timing, info, error = measured(fit, observe, torch, data, ["A", "B"], 1)
        self.assertIsNone(error)
        self.assertTrue(np.all(data == 1) and np.all(matrix == 0))
        self.assertEqual(labels, ["A", "B"])
        self.assertEqual(torch.cuda.events, [("seed", 1), "sync", "fit", "sync"])
        self.assertEqual(timing["attempt_fit_seconds"], timing["fit_seconds"])
        self.assertAlmostEqual(timing["fit_seconds"], info["fit_end_perf_counter"] - info["fit_start_perf_counter"])

    def test_native_exception_has_clock_and_stop_sync_without_success(self):
        torch = FakeTorch()
        def fail(*unused):
            torch.cuda.events.append("fit")
            raise RuntimeError("native cycle")
        with redirect_stderr(io.StringIO()):
            matrix, labels, timing, info, error = measured(fail, observe, torch, np.ones((5,2)), ["A","B"], 4)
        self.assertIsNone(matrix)
        self.assertIsNone(labels)
        self.assertIn("native cycle", error)
        self.assertNotIn("fit_seconds", timing)
        self.assertGreater(timing["attempt_fit_seconds"], 0)
        self.assertEqual(torch.cuda.events, [("seed", 4), "sync", "fit", "sync"])

    def test_small_rai_cpu_ci_and_true_andrey_dispatch(self):
        evidence = {"cuda_counts": {"gpu_tests": 0}, "torch_peak_allocated_bytes": 10, "torch_allocated_before_fit_bytes": 3}
        self.assertEqual(dispatch("whydra-cuda", "RAI", evidence), ("cuda_initialized_cpu_ci", True))
        self.assertFalse(dispatch("whydra-cuda", "PC", evidence)[1])
        self.assertTrue(dispatch("andrey-cuda", "FCI", {"cuda_counts": {"corrcoef|cuda": 1}})[1])
        self.assertFalse(dispatch("andrey-cuda", "FCI", {"cuda_counts": {"corrcoef|cuda":1, "corrcoef|numpy":1}})[1])

    def test_block_order_counterbalances_across_sizes_and_repeats(self):
        order = [ordered_modes(seed,index) for index in range(6) for seed in range(5)]
        self.assertEqual(order.count(("cold","warm")), 15)
        self.assertEqual(order.count(("warm","cold")), 15)


if __name__ == "__main__":
    unittest.main()
