"""Frozen-case loading and seed handling without launching GPU work."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baseline_impl'))
import compare_skeleton


class SkeletonInputTests(unittest.TestCase):
    def test_reads_each_study_width_in_recipe_order(self):
        def fixture(data, nodes, library):
            graph = np.zeros((len(nodes), len(nodes)), dtype=bool)
            graph[0, 1] = graph[1, 0] = True
            return graph, 1.0, {}

        with tempfile.TemporaryDirectory() as tmp, patch.object(compare_skeleton, 'run_cupc', fixture):
            root = Path(tmp)
            args = argparse.Namespace(dataset=root, output=root, library=None, worker='cupc', repeat_seed=4)
            for size in (10, 50, 100, 150, 250, 500):
                with self.subTest(size=size):
                    nodes = [f'X{i}' for i in reversed(range(size))]
                    np.save(root / 'data.npy', np.zeros((32, size)))
                    (root / 'recipe.json').write_text(json.dumps({'spec': {'rows': 32}, 'nodes': nodes}))
                    compare_skeleton.fit(args)
                    row = json.loads((root / 'cupc.json').read_text())
                    self.assertEqual(row['nodes'], nodes)
                    self.assertEqual(row['edges'], [[nodes[0], nodes[1]]])
            np.save(root / 'data.npy', np.zeros((31, size)))
            with self.assertRaisesRegex(ValueError, 'frozen recipe'):
                compare_skeleton.fit(args)


if __name__ == '__main__':
    unittest.main()
