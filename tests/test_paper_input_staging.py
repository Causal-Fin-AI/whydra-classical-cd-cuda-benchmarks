import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup"))
import stage_paper_inputs as stage


class PaperStagingTests(unittest.TestCase):
    def test_paper_manifest_fixes_input_sizes_order_and_truth(self):
        plan = stage.manifest()
        self.assertEqual([c["variables"] for c in plan["cases"]], [10, 50, 100, 150, 250, 500])
        self.assertEqual(plan["paper_provenance"]["reconstructed_sizes"], [150, 250])
        for case in plan["cases"]:
            self.assertEqual((case["seed"], case["rows"], case["family"]), (0, 10000, "mixed"))
            self.assertEqual(case["truth_status"], {"cpdag": "ok", "pag": "ok"})
            self.assertEqual(len(set(case["nodes"])), case["variables"])

    def test_csv_twin_is_rebuilt_with_frozen_node_order_and_float_precision(self):
        expected = b"X7,X2\n0.10000000000000001,-0\n1.25,2\n"
        case = {"variables": 2, "rows": 2, "nodes": ["X7", "X2"],
                "files": {"data.csv": hashlib.sha256(expected).hexdigest()}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = b"{'descr': '<f8', 'fortran_order': False, 'shape': (2, 2), }\n"
            npy = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack("<4d", .1, -0.0, 1.25, 2)
            (root / "data.npy").write_bytes(npy)
            stage.write_csv(root, case)
            self.assertEqual((root / "data.csv").read_bytes(), expected)
            (root / "data.npy").write_bytes(npy + b"trailing")
            with self.assertRaisesRegex(ValueError, "trailing"):
                stage.write_csv(root, case)


if __name__ == "__main__":
    unittest.main()
