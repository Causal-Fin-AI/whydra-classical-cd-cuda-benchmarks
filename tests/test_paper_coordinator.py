"""Exercise phase ordering, failure and liveness rules without running discovery."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_paper


class PaperCoordinatorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'paper-sweep'
        data = self.root / 'mixed-paper-inputs'
        data.mkdir()
        shutil.copyfile(ROOT / 'setup/paper-input-manifest.json', data / 'manifest.json')
        (self.root/'runner_impl').mkdir()
        # These fixtures persist argv to check real subprocess boundaries and ordering.
        fixture = ('import json,sys\nfrom pathlib import Path\n'
                   'with Path("calls.jsonl").open("a") as f: print(json.dumps(sys.argv),file=f)\n')
        for p in (self.root/'run_size_sweep.py', self.root/'runner_impl/skeletons.py'):
            p.write_text(fixture)
        self.config = {'whydra-cuda': sys.executable}
        self.write_config()

    def write_config(self):
        (self.root/'interpreters.json').write_text(json.dumps(self.config))

    def invoke(self, *args):
        with patch.object(sys, 'argv', ['run_paper.py', '--root', str(self.root), *args]), redirect_stdout(io.StringIO()):
            run_paper.main()

    def test_waits_until_andrey_is_published_and_runs_phases_in_order(self):
        def installed(_):
            state = json.loads((self.out/'queue-status.json').read_text())
            self.assertEqual(state['state'], 'waiting')
            self.config['andrey-cuda'] = sys.executable
            self.write_config()
        with patch.object(run_paper.time, 'sleep', installed):
            self.invoke()
        calls = [json.loads(line) for line in (self.root/'calls.jsonl').read_text().splitlines()]
        self.assertEqual(len(calls), 7)
        self.assertIn('whydra-cuda', calls[0])
        self.assertTrue(calls[1][0].endswith('skeletons.py'))
        self.assertEqual(calls[1][-5:], ['0', '1', '2', '3', '4'])
        self.assertIn('--score-only', calls[2])
        self.assertIn('andrey-cuda', calls[3])
        self.assertIn('--score-only', calls[4])
        self.assertIn('retry', calls[5])
        self.assertIn('--score-only', calls[6])
        self.assertEqual(json.loads((self.out/'queue-status.json').read_text())['state'], 'finished')

    def test_queued_coordinator_claims_device_after_layered_study_releases_it(self):
        lock = run_paper.locked(self.root/'results/queue.lock')
        lock.__enter__()
        def release(_):
            queued = json.loads((self.out/'queue-status.json').read_text())
            self.assertEqual(queued['state'], 'queued')
            self.assertTrue(run_paper.still_running(queued['coordinator']))
            with self.assertRaisesRegex(RuntimeError, 'Another benchmark'):
                self.invoke('--wait-for-layered', '--whydra-only')
            lock.__exit__(None, None, None)
        with patch.object(run_paper.time, 'sleep', release):
            self.invoke('--wait-for-layered', '--whydra-only')
        self.assertEqual(json.loads((self.out/'queue-status.json').read_text())['state'], 'finished')

    def test_refuses_a_live_child_and_preserves_receipt(self):
        self.out.mkdir()
        identity = run_paper.process_identity(__import__('os').getpid())
        receipt = self.out/'queue-status.json'
        receipt.write_text(json.dumps({'child': identity}))
        with self.assertRaisesRegex(RuntimeError, 'live child'):
            self.invoke('--whydra-only')
        self.assertEqual(json.loads(receipt.read_text()), {'child': identity})
        self.assertFalse((self.root/'calls.jsonl').exists())

    def test_refuses_layered_or_device_lock_before_dispatch(self):
        for name in ('queue.lock', 'launcher.lock'):
            with self.subTest(name=name), run_paper.locked(self.root/'results'/name):
                with self.assertRaisesRegex(RuntimeError, 'Another benchmark'):
                    self.invoke('--whydra-only')
        self.assertFalse((self.root/'calls.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
