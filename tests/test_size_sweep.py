import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_size_sweep import check_retry_build, decision, group


def task(size, seed=0, library="whydra-cuda", algorithm="PC"):
    return dict(library=library, algorithm=algorithm, seed=seed, graph_seed=0, dataset_id=f"mixed-{size}",
                family="mixed", suite="scaling", nodes=list(range(size)))


class SizeSweepPolicyTests(unittest.TestCase):
    def test_retry_requires_same_whydra_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = out / "results/manifest.json"
            manifest.parent.mkdir()
            pin = {"version": "0.2.1", "extensions": {"rai.pyd": "pinned"}}
            for identity in ({}, {"whydra": {"version": "0.2.0"}},
                             {"whydra": {**pin, "extensions": {"rai.pyd": "different"}}}):
                manifest.write_text(json.dumps({"identity": identity}))
                with self.assertRaisesRegex(ValueError, "same Whydra build"):
                    check_retry_build(out, pin)
            manifest.write_text(json.dumps({"identity": {"whydra": pin}}))
            check_retry_build(out, pin)

    def test_initial_timeout_only_skips_its_own_followup_seeds(self):
        first = task(10)
        finished = {(*group(first), 0): {"status": "timeout", "source": "initial-10-r0"}}
        self.assertEqual(decision(task(10, 1), "initial", finished, {}, [])["status"],
                         "skipped_after_repeat_zero_timeout")
        self.assertIsNone(decision(task(50), "initial", finished, {}, [(first, "initial-10-r0")]))

    def test_retry_uses_only_timeout_eligible_configurations(self):
        first = task(10)
        self.assertEqual(decision(first, "retry", {}, {}, [])["status"], "awaiting_initial")
        self.assertEqual(decision(first, "retry", {}, {group(first): {0: "ok"}}, [])["status"],
                         "initial_limit_not_reached")
        self.assertIsNone(decision(first, "retry", {}, {group(first): {0: "timeout"}}, []))

    def test_retry_inference_preserves_source_and_never_crosses_algorithms_or_devices(self):
        first, later = task(10), task(50)
        history = [(first, "retry-10-r0")]
        previous = {group(later): {0: "timeout"}}
        self.assertEqual(decision(later, "retry", {}, previous, history),
                         {"status": "timeout_inferred", "source": "retry-10-r0"})
        for other in (task(50, algorithm="FCI"), task(50, library="andrey-cuda"), task(5)):
            self.assertIsNone(decision(other, "retry", {}, {group(other): {0: "timeout"}}, history))


if __name__ == "__main__":
    unittest.main()
