"""Compare cuPC-S and Whydra's CUDA PC-stable skeleton on one frozen classical case."""

import argparse
import ctypes
import hashlib
import json
import os
import random
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys
import time

import numpy as np

CUPC_COMMIT = '8ed927c72e45fc20cc9f3956dcfa2d6ffa200316'
DEPTH_LIMIT = 14


def run_cupc(data, nodes, library):
    n, p = data.shape
    solver = ctypes.CDLL(str(library.resolve())).Skeleton
    integer = ctypes.POINTER(ctypes.c_int)
    integer_array = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    real_array = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    solver.argtypes = [real_array, integer, integer_array, real_array, integer, integer, real_array, integer_array]
    solver.restype = None
    t0 = time.perf_counter()
    cpu_start = time.process_time()
    corr = np.ascontiguousarray(np.corrcoef(data, rowvar=False), dtype=np.float64)
    thresholds = NormalDist().inv_cdf(0.975) / np.sqrt(n - 3.0 - np.arange(DEPTH_LIMIT + 1))
    graph = np.empty((p, p), dtype=np.int32)
    pmax = np.empty((p, p), dtype=np.float64)
    sepsets = np.empty((p, p, DEPTH_LIMIT), dtype=np.int32)
    p_value, depth, limit = ctypes.c_int(p), ctypes.c_int(), ctypes.c_int(DEPTH_LIMIT)
    solver(corr, ctypes.byref(p_value), graph, thresholds, ctypes.byref(depth), ctypes.byref(limit), pmax, sepsets)
    cpu_seconds = time.process_time() - cpu_start
    elapsed = time.perf_counter() - t0  # cuPC returns after synchronous device-to-host copies.
    if not np.isin(graph, (0, 1)).all():
        raise ValueError('cuPC returned a non-binary adjacency matrix')
    return graph.astype(bool), elapsed, {'source': CUPC_COMMIT, 'conditioning_cap': DEPTH_LIMIT,
                                        'returned_level': depth.value, 'reached_cap': depth.value >= DEPTH_LIMIT,
                                        'fit_cpu_seconds': cpu_seconds,
                                        'fit_cpu_percent_of_one_core': 100 * cpu_seconds / elapsed}


def run_whydra(data, nodes, library):
    import torch
    from whydra.algorithms.graph_core.cuda_graph_batch import run_skeleton
    from whydra.algorithms.graph_core.causal_graph import CausalGraph
    from whydra.algorithms.graph_core.independence_tests import CIT
    from whydra.algorithms.standalone.skeleton import SkeletonDiscovery

    t0 = time.perf_counter()
    cpu_start = time.process_time()
    cg = CausalGraph(data.shape[1], nodes, device='cuda')
    cg.set_ind_test(CIT(data, method='fisherz'))
    discovery = SkeletonDiscovery(cg, alpha=0.05, stable=True, n_jobs=1, device='cuda')
    # This is the resident PC skeleton path in the pinned Whydra version. The host
    # epilogue materializes the endpoint matrix required for adjacency-only scoring.
    device_graph, hits, _, fallback = discovery._run_cuda_skeleton(fci=False, to_host=True)
    if fallback is not None:
        raise RuntimeError(f'The frozen graph exceeded the native CUDA skeleton depth at {fallback}')
    discovery._epilogue_from_device(device_graph, hits)
    skeleton = cg.G.graph != 0
    torch.cuda.synchronize()
    cpu_seconds = time.process_time() - cpu_start
    elapsed = time.perf_counter() - t0
    tests = getattr(run_skeleton, 'last_n_tests', None)
    depth = getattr(run_skeleton, 'last_depth', None)
    if not device_graph.is_cuda or not tests or tests <= 0 or depth is None:
        raise RuntimeError(f'Missing evidence of a CUDA skeleton search: tests={tests}, depth={depth}')
    return skeleton, elapsed, {'device': str(device_graph.device), 'conditioning_cap': None,
                               'gpu_tests': int(tests), 'last_depth': int(depth), 'fit_cpu_seconds': cpu_seconds,
                               'fit_cpu_percent_of_one_core': 100 * cpu_seconds / elapsed}


def fit(args):
    data = np.load(args.dataset / 'data.npy', allow_pickle=False)
    recipe = json.loads((args.dataset / 'recipe.json').read_text())
    nodes = recipe['nodes']
    if (data.shape != (recipe['spec']['rows'], len(nodes)) or len(nodes) < 2
            or len(set(nodes)) != len(nodes) or not np.isfinite(data).all()):
        raise ValueError(f'Input shape, node labels or finite values differ from the frozen recipe: {data.shape}')
    if data.shape[0] <= DEPTH_LIMIT + 3:
        raise ValueError('Insufficient observations for the cuPC Fisher-Z conditioning range')
    random.seed(args.repeat_seed)
    np.random.seed(args.repeat_seed)
    run = {'cupc': run_cupc, 'whydra': run_whydra}[args.worker]
    skeleton, seconds, details = run(data, nodes, args.library)
    if not np.array_equal(skeleton, skeleton.T) or np.any(skeleton.diagonal()):
        raise ValueError('Asymmetric skeleton or nonzero diagonal')
    edges = [[nodes[i], nodes[j]] for i, j in zip(*np.nonzero(np.triu(skeleton, k=1)))]
    row = {'status': 'ok', 'seconds': seconds, 'details': details, 'nodes': nodes, 'edges': edges}
    (args.output / f'{args.worker}.json').write_text(json.dumps(row))


def score(rows, dataset):
    from whydra_metrics import Edge, Graph, skeleton_counts

    truth = json.loads((dataset / 'truth_cpdag.json').read_text())
    oracle = Graph(truth['nodes'], [Edge(e['source'], e['target'], e['source_endpoint'], e['target_endpoint'])
                                   for e in truth['edges']], 'CPDAG')
    for row in rows.values():
        if row['status'] != 'ok':
            continue
        # Only the unordered pairs enter the metric; orientation scores are inapplicable.
        undirected = Graph(row['nodes'], [Edge(s, t, 'tail', 'tail') for s, t in row['edges']], 'CPDAG')
        counts = skeleton_counts(oracle, undirected)
        row['metrics'] = {f'skeleton_{key}': getattr(counts, key) for key in ('tp','tn','fp','fn','precision','recall','f1')}
        row['metrics']['adjacency_shd'] = counts.adjacency_shd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Directory unique to this case')
    parser.add_argument('--repeat-seed', type=int, default=0)
    parser.add_argument('--worker', choices=['cupc', 'whydra'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        fit(args)
        return
    records = {}
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for worker in ('cupc', 'whydra'):
        cmd = [sys.executable, __file__, '--dataset', str(args.dataset), '--library', str(args.library),
               '--output', str(args.output), '--repeat-seed', str(args.repeat_seed), '--worker', worker]
        with (args.output / f'{worker}.log').open('w') as stream:
            try:
                proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, timeout=1800)
            except subprocess.TimeoutExpired:
                records[worker] = {'status': 'timeout', 'limit_seconds': 1800}
                continue
        if proc.returncode:
            records[worker] = {'status': 'failed', 'exit_code': proc.returncode}
        else:
            records[worker] = json.loads((args.output / f'{worker}.json').read_text())
    score(records, args.dataset)
    result = {'dataset': args.dataset.name, 'data_sha256': hashlib.sha256((args.dataset/'data.npy').read_bytes()).hexdigest(),
              'records': records, 'scope': 'PC skeleton from already loaded observations to host matrix, fresh process; zero warmups',
              'repeat_seed': args.repeat_seed, 'alpha': 0.05, 'ci': 'Fisher-Z'}
    if all(row['status'] == 'ok' for row in records.values()):
        a, b = [{frozenset(edge) for edge in row['edges']} for row in records.values()]
        result['skeleton_symmetric_difference'] = len(a ^ b)
        result['cupc_seconds_over_whydra_seconds'] = records['cupc']['seconds'] / records['whydra']['seconds']
    receipt = args.output / 'comparison.json'
    temporary = receipt.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
    temporary.replace(receipt)


if __name__ == '__main__':
    main()
