"""Check timing labels, input isolation and publication safeguards for paired results."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_tables as p


class PairedTablesTests(unittest.TestCase):
    def test_numeric_invalid_uses_fit_clock_and_preserves_audit_meaning(self):
        rows = [p.Repeat(p.Slot('failed'), {'error': 'ValueError: invalid cpdag: cycle', 'stage': 'measured_fit',
                  'attempt_fit_seconds': value, 'total_seconds': 99}, 1800) for value in (1, 2, 3, 4, 5)]
        self.assertEqual(p.timing(rows, 0), '3<sup>++</sup>')
        rows[0].raw['stage'] = 'warmup'
        self.assertEqual(p.timing(rows, 0), '×')
        accepted = p.Repeat(p.Slot('ok', True, .25, 'reject'), {}, 1800)
        self.assertEqual(p.timing([accepted], 4), '0.25† (1/5)‡')
        self.assertEqual(p.timing([p.Repeat(p.Slot('timeout'), {}, 10800)], 0), '10,800 (TMO)')
        self.assertEqual(p.timing([p.Repeat(p.Slot('timeout_inferred'), {}, 10800)], 0), 'TMO (inferred)')

    def test_final_scores_must_match_raw_receipts_and_cover_policy_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'manifest.json'
            manifest.write_text('{}')
            path = root / 'metrics.json'
            tasks = {'measured': {}, 'policy_skip': {}}
            receipts = {'measured': {'status': 'ok', 'fit_seconds': 2.0, 'graph_hash': 'g'}}
            with self.assertRaisesRegex(ValueError, 'requires completed scoring'):
                p.verify_final_scores(path, manifest, tasks, receipts)
            report = dict(provenance={'runs': [{'run': 'x', 'manifest_sha256': p.hashlib.sha256(manifest.read_bytes()).hexdigest()}]},
                attempts=[{'id': 'measured', 'current': True, 'run': 'x', 'raw_status': 'ok', 'graph_hash': 'g',
                           'resources': {'fit_seconds': {'status': 'ok', 'value': 2.0}}}])
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'missing planned slots'):
                p.verify_final_scores(path, manifest, tasks, receipts)
            report['attempts'].append({'id': 'policy_skip', 'current': True, 'run': 'x', 'raw_status': 'not_run', 'graph_hash': None})
            path.write_text(json.dumps(report))
            p.verify_final_scores(path, manifest, tasks, receipts)
            receipts['measured']['fit_seconds'] = 1.99
            with self.assertRaisesRegex(ValueError, 'stale fit time'):
                p.verify_final_scores(path, manifest, tasks, receipts)

    def test_interim_frozen_manifest_and_mode_mismatch(self):
        cases = p.load(p.MANIFEST)['cases']
        warm_hash = next(c for c in cases if c['variables'] == 10)['files']['data.npy']
        tasks = [dict(id=f'{lib}-{a}-{c["id"]}-{seed}', library=lib, algorithm=a, seed=seed, nodes=c['nodes'],
                      limits={'timeout_seconds': 1800}, n_jobs=1, graph_seed=0, dataset_id=c['id'], timing_mode='cold', warmup_data_sha256=warm_hash)
                 for a, lib in p.FULL for c in cases for seed in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'No matched'):
                p.measurements(root, interim=True)
            phase = root / 'cold/results'
            phase.mkdir(parents=True)
            (phase / 'manifest.json').write_text(json.dumps({'identity': {'dataset_manifest_sha256': p.PAPER_SHA}, 'tasks': tasks}))
            record = phase / 'settings' / tasks[0]['id'] / 'record.json'
            record.parent.mkdir(parents=True)
            raw = {'status': 'invalid_graph', 'fit_seconds': .125, 'attempt_fit_seconds': .125,
                   'details': {'timing_mode': 'cold', 'timing_protocol': p.FULL_PROTOCOL, 'warmups': 0}}
            record.write_text(json.dumps({'task': tasks[0], 'result': raw}))
            output = p.measurements(root, interim=True)
            self.assertIn('Interim checkpoint', output)
            self.assertIn('0.125<sup>++</sup> (1/5)‡', output)
            self.assertIn('| PC | Andrey (hybrid) | warm | — |', output)
            self.assertEqual(output.count('<sup>++</sup>'), 2)
            with self.assertRaisesRegex(ValueError, 'finished coordinator'):
                p.measurements(root)
            raw['details']['timing_mode'] = 'warm'
            record.write_text(json.dumps({'task': tasks[0], 'result': raw}))
            with self.assertRaisesRegex(ValueError, 'timing mode'):
                p.measurements(root, interim=True)


if __name__ == '__main__':
    unittest.main()
