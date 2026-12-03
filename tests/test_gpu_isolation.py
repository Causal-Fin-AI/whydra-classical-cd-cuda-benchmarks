import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner_impl"))
from gpu_isolation import BoundedProbe, Gate, continuity_error, guarded, new_readings


def gpu(board=0, owned=0, external=0):
    return {"board_sm": board, "owned_sm": owned, "external_sm": external}


class GPUGateTests(unittest.TestCase):
    def test_driver_timeout_preserves_admission_deadline(self):
        release = threading.Event()
        probe = BoundedProbe()
        with patch("gpu_isolation.DRIVER_TIMEOUT_SECONDS", 0.02):
            try:
                with self.assertRaises(TimeoutError):
                    probe.call(release.wait)
                with self.assertRaisesRegex(TimeoutError, "previous"):
                    probe.call(lambda: None)
            finally:
                release.set()
                probe.thread.join(timeout=1)
        self.assertEqual(probe.call(lambda: 3), 3)

    def test_rejects_missing_intervals_and_nonparallel_wall_clock(self):
        self.assertIsNone(continuity_error((105.3,25.3), (104,24)))
        self.assertIsNotNone(continuity_error((115.3,35.3), (104,24)))
        self.assertIsNotNone(continuity_error((106.5,24.5), (104,24)))
        self.assertIsNotNone(continuity_error((103,25), (104,24)))
    def test_driver_samples_are_recent_deduplicated_and_checked_independently_per_pid(self):
        def row(pid, stamp, sm):
            return SimpleNamespace(pid=pid, timeStamp=stamp, smUtil=sm)
        latest, values = new_readings([row(4, 1, 98), row(5, 8000003, 93), row(5, 8000005, 88),
                                       row(7, 8000004, 3), row(8, 12000000, 99)], 8000002, 10000000)
        self.assertEqual((latest, values), (8000005, {5: 93, 7: 3}))
        self.assertEqual(new_readings([row(5, 8000005, 93)], latest, 10000000), (latest, {}))

    def test_gate_requires_ten_consecutive_low_admission_samples(self):
        with patch("gpu_isolation.time.sleep"):
            gate = Gate(None, "case", "1")
            with patch.object(gate, "sample", side_effect=[gpu()]*4 + [gpu(90, 0, 95)] + [gpu()]*10) as samples:
                gate.wait()
            self.assertEqual(samples.call_count, 15)

    def test_foreign_streak_and_own_work_are_distinct(self):
        gate = Gate(None, "case", "1")
        with patch.object(gate, "sample", side_effect=[gpu(97, 96, 0)]*3 + [gpu(87, 20, 39)]*3):
            for i in range(5):
                self.assertFalse(gate.running([i]))
            self.assertTrue(gate.running([9]))
        self.assertIn("External process", gate.reason)
        self.assertEqual(gate.owned, {0, 1, 2, 3, 4, 9})

    def test_bad_attempt_is_excluded_before_visible_publication_and_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            out = base / "cold/results/settings/case"
            evidence = base / "gpu-isolation"
            calls = []
            def run(directory, gate):
                self.assertFalse(out.exists())
                calls.append(directory)
                (directory / "record.json").write_text(json.dumps({"pass": len(calls)}))
                if len(calls) == 1:
                    gate.reason = "contended"
                return len(calls)
            with patch.object(Gate, "wait"), patch.object(Gate, "after"):
                self.assertEqual(guarded(evidence, "cold/results/case", out, run), 2)
            self.assertEqual(json.loads((out / "record.json").read_text()), {"pass": 2})
            self.assertFalse((out / "attempts").exists())
            rejected, = (evidence / "excluded").rglob("record.json")
            self.assertEqual(json.loads(rejected.read_text()), {"pass": 1})
            self.assertEqual([json.loads(x)["state"] for x in (evidence / "ledger.jsonl").read_text().splitlines()],
                ["waiting_for_idle", "admitted_to_run", "excluded", "waiting_for_idle", "admitted_to_run", "accepted_measurement"])


if __name__ == "__main__":
    unittest.main()
