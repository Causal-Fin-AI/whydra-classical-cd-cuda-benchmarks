"""Recompute adjacency/endpoint scores directly from frozen truths and saved fits.

No producer, collector or table-rendering code is imported. Run on a ZIP
containing one or multiple paper study directories.
"""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile


MANIFEST_SHA = '8f9245025e4a1e25494d928ad09ab7671289d6bcb29bd45af689b12135b24c62'
SIZES = (10, 50, 100, 150, 250, 500)
ALGORITHMS = {'whydra-cuda': ('PC', 'FCI', 'RAI'), 'andrey-cuda': ('PC', 'FCI')}


def adjacency(ref, pred, n):
    tp, fp, fn = len(ref & pred), len(pred - ref), len(ref - pred)
    return {
        'skeleton_tp': tp, 'skeleton_tn': n * (n - 1) // 2 - tp - fp - fn,
        'skeleton_fp': fp, 'skeleton_fn': fn, 'adjacency_shd': fp + fn,
        'skeleton_precision': tp / (tp + fp) if tp + fp else None,
        'skeleton_recall': tp / (tp + fn) if tp + fn else None,
        'skeleton_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def marks(graph):
    result = {}
    for edge in graph['edges']:
        u, v = edge['source'], edge['target']
        a, b = edge['source_endpoint'], edge['target_endpoint']
        if u > v:
            u, v, a, b = v, u, b, a
        assert u != v and (u, v) not in result, (u, v)
        result[u, v] = a, b
    return result


def distance(expected, actual):
    absent = None, None
    return sum(a != b for key in expected.keys() | actual.keys()
               for a, b in zip(expected.get(key, absent), actual.get(key, absent)))


def validate(zip_path, data, interim=False):
    manifest = (data / 'manifest.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA
    cases = {c['id']: c for c in json.loads(manifest)['cases']}
    plan = {(lib, alg, c['id'], seed) for lib, algorithms in ALGORITHMS.items()
            for alg in algorithms for c in cases.values() for seed in range(5)}
    assert len(plan) == 150
    assert sorted(c['variables'] for c in cases.values()) == list(SIZES)

    @lru_cache(maxsize=None)
    def truth(cid, kind):
        case = cases[cid]
        filename = f'truth_{kind}.json'
        contents = (data / case['path'] / filename).read_bytes()
        assert hashlib.sha256(contents).hexdigest() == case['files'][filename]
        return marks(json.loads(contents))

    def typed(payload):
        from whydra_metrics import Edge, Graph
        return Graph(payload['nodes'],[Edge(e['source'],e['target'],e['source_endpoint'],e['target_endpoint'])
                     for e in payload['edges']],payload['kind'].upper())

    @lru_cache(maxsize=None)
    def sid(cid, serialized):
        import numpy as np
        from whydra_metrics import Edge, Graph, sid_whydra
        c=cases[cid]
        folder=data/c['path']
        recipe=json.loads((folder/'recipe.json').read_bytes())
        assert not recipe['hidden_nodes'] and recipe['adjacency_convention']=='A[i,j]=1 means i causes j'
        complete=recipe['complete_nodes']
        for f in ('recipe.json','adjacency.npy','truth_cpdag.json'):
            assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==c['files'][f]
        a=np.load(folder/'adjacency.npy',allow_pickle=False)
        dag=Graph(complete,[Edge(complete[int(i)],complete[int(j)]) for i,j in zip(*np.nonzero(a))],'DAG')
        oracle=typed(json.loads((folder/'truth_cpdag.json').read_bytes()))
        return sid_whydra(dag,typed(json.loads(serialized)),oracle,max_path_visits=100000,
                          max_orientations=100000,assume_valid_graphs=True)

    with ZipFile(zip_path) as z:
        names = set(z.namelist())
        assert len(names) == len(z.namelist())
        def read(name):
            return json.loads(z.read(name))
        source = sorted(n.removesuffix('results/manifest.json') for n in names
                        if n.endswith('/results/manifest.json') or n == 'results/manifest.json')
        assert source, 'No full graph plans in archive'
        for root in source:
            for phase, scored in [('results', 'metrics'), ('retries', 'retry-metrics')]:
                if f'{root}{scored}/metrics.json' not in names:
                    continue
                policy = read(f'{root}{phase}/policy.json') if f'{root}{phase}/policy.json' in names else {}
                tasks = {t['id']: t for t in read(f'{root}{phase}/manifest.json')['tasks']}
                assert {(t['library'], t['algorithm'], t['dataset_id'], t['seed']) for t in tasks.values()} == plan
                current = [r for r in read(f'{root}{scored}/metrics.json')['attempts'] if r['current']]
                assert len(current) == 150 and {r['id'] for r in current} == tasks.keys()
                counts = Counter()
                for row in current:
                    t = tasks[row['id']]
                    cid = t['dataset_id']
                    assert row['task'] == t
                    assert t['nodes'] == cases[cid]['nodes'] and t['graph_seed'] == 0 and t['n_jobs'] == 1
                    assert t['parameters']['alpha'] == 0.05 and t['parameters']['max_cond_vars'] is None
                    assert t['parameters']['ci_test'] == 'fisherz' and t['limits']['timeout_seconds'] == (1800 if phase=='results' else 10800)
                    rec = f"{root}{phase}/settings/{t['id']}/record.json"
                    if rec not in names:
                        assert row['raw_status'] == 'not_run' and (interim or t['id'] in policy)
                        counts['unmeasured'] += 1
                        continue
                    record = read(rec)
                    result = record['result']
                    assert record['task'] == t
                    if interim and row['raw_status'] == 'not_run':
                        counts['pending_score'] += 1
                        continue
                    assert row['raw_status'] == result['status']
                    assert row['resources']['fit_seconds']['value'] == result.get('fit_seconds')
                    counts[result['status']] += 1
                    if result['status']=='ok' and len(t['nodes']) in (100,500):
                        trace=io.StringIO(gzip.decompress(z.read(rec.replace('record.json','processes.csv.gz'))).decode())
                        samples={}
                        for sample in csv.DictReader(trace):
                            samples.setdefault(sample['unix_time'],[]).append(sample['rss_bytes'])
                        peaks=[sum(map(int,values)) for values in samples.values() if all(values)]
                        assert row['resources']['peak_rss_mib']['value']==max(peaks)/2**20
                        assert row['resources']['peak_accelerator_mib']['value']==(result['resources'].get('peak_accelerator_mib') or {}).get('value')
                    if row['outcome']['outcome'] != 'passed':
                        continue
                    assert result['status'] == 'ok' and row['outcome']['valid']
                    assert result['graph_hash'] == row['graph_hash']
                    enc = json.dumps(result['graph'], sort_keys=True, separators=(',', ':')).encode()
                    assert hashlib.sha256(enc).hexdigest() == result['graph_hash']
                    assert set(result['graph']['nodes']) == set(t['nodes'])
                    pred = marks(result['graph'])
                    ref = truth(cid, 'pag' if t['algorithm'] == 'FCI' else 'cpdag')
                    scores = adjacency(ref.keys(), pred.keys(), len(t['nodes']))
                    scores['endpoint_shd'] = distance(ref, pred)
                    reported_sid=row['quality']['metrics']['sid_whydra']
                    if reported_sid['status']=='ok' and row['quality']['validation']['sid_reference']['value'] is True:
                        scores['sid_whydra']=sid(cid,json.dumps(result['graph'],sort_keys=True))
                    for metric, value in scores.items():
                        reported = row['quality']['metrics'][metric]
                        assert reported['status'] == 'ok' and math.isclose(value, reported['value']), (t['id'], metric, value, reported)
                    counts['audited_pass'] += 1
                print(root, phase, dict(counts))
            pairs = set()
            for name in sorted(n for n in names if n.startswith(f'{root}skeleton/') and n.endswith('/comparison.json')):
                case = read(name)
                cid, seed = case['dataset'], case['repeat_seed']
                assert (cid, seed) not in pairs and case['data_sha256'] == cases[cid]['files']['data.npy']
                pairs.add((cid, seed))
                assert set(case['records']) == {'cupc', 'whydra'}
                estimates = []
                for lib, arm in case['records'].items():
                    if arm['status'] != 'ok':
                        continue
                    assert list(arm['nodes']) == cases[cid]['nodes']
                    pred = set(tuple(sorted((u, v))) for u,v in arm['edges'])
                    assert len(pred) == len(arm['edges']) and all(u != v for u,v in pred)
                    assert arm['seconds'] > 0
                    expected = adjacency(truth(cid, 'cpdag').keys(), pred, len(arm['nodes']))
                    for metric, value in expected.items():
                        assert math.isclose(arm['metrics'][metric], value), (cid, seed, lib, metric)
                    estimates.append(pred)
                if len(estimates) == 2:
                    assert case['skeleton_symmetric_difference'] == len(estimates[0] ^ estimates[1])
            if pairs:
                allowed = {(cid, i) for cid in cases for i in range(5)}
                assert pairs <= allowed if interim else pairs == allowed
                print(root, 'skeleton pairs', len(pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    parser.add_argument('--data', type=Path, default=Path('mixed-paper-inputs'))
    args = parser.parse_args()
    validate(args.zip, args.data)
