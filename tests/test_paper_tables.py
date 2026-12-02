import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_tables import SKIPPED, Slot, choose_slots, observation, read_phase, render, skeleton_table, table_cell


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class PaperTableTests(unittest.TestCase):
    def test_partial_and_superseded_timeouts(self):
        tids = ["r0", "r1", "r2"]
        first = {"r0": Slot("timeout"), "r1": Slot(SKIPPED), "r2": Slot(SKIPPED)}
        effective, pending = choose_slots(tids, first, {})
        self.assertEqual(pending, 3)
        self.assertEqual(table_cell(effective, 1, pending), ("TMO‡", None))
        retried = {"r0": Slot("ok", True, 3, "pass"), "r1": Slot("ok", True, 21, "reject")}
        effective, pending = choose_slots(tids, first, retried)
        self.assertEqual(pending, 1)
        self.assertEqual(table_cell(effective, 1, pending), ("12 (1)†‡", 12))
        inferred = {"r0": Slot("timeout_inferred"), "r1": Slot(SKIPPED), "r2": Slot(SKIPPED)}
        effective, pending = choose_slots(tids, first, inferred)
        self.assertEqual(pending, 0)
        self.assertEqual(table_cell(effective, 1, pending), ("TMO", None))
        self.assertFalse(any(s.measured for s in effective))

    def test_no_return_unaudited_and_stale_score(self):
        self.assertEqual(table_cell([Slot("not_run")], 1, 1)[0], "—")
        self.assertEqual(table_cell([Slot("invalid_graph"), Slot("timeout")], 1, 0)[0], "×")
        result = {"status": "ok", "graph_hash": "current", "fit_seconds": 2}
        metric = {"raw_status": "ok", "graph_hash": "old", "outcome": {"outcome": "passed"}}
        self.assertEqual(table_cell([observation(result, metric)], 1, 0)[0], "2 (1)?")
        metric.update(graph_hash="current", outcome={"outcome": "rejected_posthoc"})
        self.assertEqual(table_cell([observation(result, metric)], 1, 0)[0], "2 (1)†")
        metric["resources"] = {"fit_seconds": {"status": "ok", "value": 500}}
        self.assertEqual(table_cell([observation(result, metric)], 1, 0)[0], "2 (1)?")

    def test_end_to_end_fastest_median_and_audit_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            study = Path(temp)
            tasks, attempts = [], []
            for workers, times, states in ((1, [1, 8, None], ["passed", "passed", None]),
                                          (2, [4, 4, 4], ["rejected_posthoc"] * 3)):
                for seed, (fit, state) in enumerate(zip(times, states)):
                    tid = f"w{workers}-r{seed}"
                    task = {"id": tid, "algorithm": "PC", "library": "test", "dataset_id": "case",
                            "seed": seed, "nodes": list(range(100)), "n_jobs": workers, "limits": {}}
                    tasks.append(task)
                    if fit is not None:
                        attempts.append({"run": "initial", "task": task, "id": tid, "current": True, "raw_status": "ok", "graph_hash": "graph",
                            "outcome": {"outcome": state}, "resources": {"fit_seconds": {"value": fit}},
                            "quality": {}})
            manifest = study / "results/manifest.json"
            write(manifest, {"tasks": tasks, "identity": {}})
            sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            write(study / "metrics/metrics.json", {"provenance": {"runs": [{"run": "initial", "manifest_sha256": sha}]}, "attempts": attempts})
            result = render(study)
            self.assertIn("**4 (2)†‡**", result)
            self.assertIn("40.0% (2/5)", result)
            self.assertIn("2/0/0 | 1 |", result)
            self.assertIn("0/3/0 | 0 |", result)

    def test_selects_current_phase_and_planned_task_and_counts_measured_only(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            tasks = [dict(id="seed-" + str(seed), algorithm="PC", library="whydra-cuda", dataset_id="case",
                          seed=seed, nodes=["X0"], n_jobs=1, limits={}) for seed in range(5)]
            m = p / "results/manifest.json"
            write(m, {"tasks": tasks, "identity": {}})
            sha = hashlib.sha256(m.read_bytes()).hexdigest()
            write(p / "results/policy.json", {"seed-3": {"status": SKIPPED}})
            rows = []
            for i, status in enumerate(["ok", "invalid_graph", "timeout"]):
                result = {"status": status, "fit_seconds": i+1, "graph_hash": "g" if i == 0 else None}
                write(p / "results/settings" / tasks[i]["id"] / "record.json", {"task": tasks[i], "result": result})
            for i, status, audit in ((0, "ok", "failed"), (4, "interrupted", "failed")):
                rows.append(dict(run="current-run", task=tasks[i], id=tasks[i]["id"], current=True, raw_status=status,
                                 graph_hash="g" if i == 0 else None, outcome={"outcome": audit},
                                 incomplete_record_evidence=["request.json"] if i == 4 else None))
            other = dict(rows[0], run="foreign-run", outcome={"outcome": "rejected_posthoc"})
            old = dict(rows[0], current=False, outcome={"outcome": "rejected_posthoc"})
            report = {"provenance": {"runs": [{"run": "current-run", "manifest_sha256": sha},
                                              {"run": "foreign-run", "manifest_sha256": "wrong"}]},
                      "attempts": [*rows, other, old]}
            target = p / "metrics/metrics.json"
            write(target, report)
            result = render(p)
            self.assertIn("totaled 3 in the 30-minute phase", result)
            self.assertIn("0.0% (0/2) | 1 |", result)
            self.assertIn("**1 (1)?‡**", result)
            bad = dict(rows[0], task=tasks[1])
            report["attempts"] = [bad]
            write(target, report)
            with self.assertRaisesRegex(ValueError, "mismatched scored task"):
                read_phase(p, "initial")
            report["attempts"] = [rows[0], rows[0]]
            write(target, report)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_phase(p, "initial")

    def test_skeleton_times_stay_separate_and_require_matching_input(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            case = {"id": "set", "variables": 10, "files": {"data.npy": "A"}}
            plan = {"first": {"dataset_id": "set", "seed": 0}, "second": {"dataset_id": "set", "seed": 1}}
            path = p / "set/repeat-0/comparison.json"
            example = {"data_sha256": "A", "repeat_seed": 0, "records": {"whydra": {"status": "timeout"},
                "cupc": {"status": "ok", "seconds": 2, "metrics": {"skeleton_f1": .5, "adjacency_shd": 3}}}}
            write(path, example)
            table = "\n".join(skeleton_table(p, [case], plan))
            self.assertIn("| 10 | cuPC-S | 2 | 1 | 1 | 0 | 2 | 0.5 | 3 |", table)
            self.assertIn("| 10 | Whydra CUDA | 2 | 1 | 0 | 1 | — | — | — |", table)
            write(path, dict(example, data_sha256="B"))
            with self.assertRaises(ValueError):
                skeleton_table(p, [case], plan)


if __name__ == "__main__":
    unittest.main()
