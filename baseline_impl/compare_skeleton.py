"""Compare cuPC-S and Whydra's CUDA PC-stable skeleton on one frozen classical case."""

import argparse
import ctypes
import gc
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


def load_solver(library):
    solver = ctypes.CDLL(str(library.resolve())).Skeleton
    integer = ctypes.POINTER(ctypes.c_int)
    integer_array = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    real_array = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    solver.argtypes = [real_array, integer, integer_array, real_array, integer, integer, real_array, integer_array]
    solver.restype = None
    return solver


def cupc_search(data, nodes, solver):
    n, p = data.shape
    corr = np.ascontiguousarray(np.corrcoef(data, rowvar=False), dtype=np.float64)
    thresholds = NormalDist().inv_cdf(0.975) / np.sqrt(n - 3.0 - np.arange(DEPTH_LIMIT + 1))
    graph = np.empty((p, p), dtype=np.int32)
    pmax = np.empty((p, p), dtype=np.float64)
    sepsets = np.empty((p, p, DEPTH_LIMIT), dtype=np.int32)
    p_value, depth, limit = ctypes.c_int(p), ctypes.c_int(), ctypes.c_int(DEPTH_LIMIT)
    solver(corr, ctypes.byref(p_value), graph, thresholds, ctypes.byref(depth), ctypes.byref(limit), pmax, sepsets)
    return graph, depth.value


def cupc_evidence(graph, depth):
    if not np.isin(graph, (0, 1)).all():
        raise ValueError('cuPC returned a non-binary adjacency matrix')
    return {'source': CUPC_COMMIT, 'conditioning_cap': DEPTH_LIMIT,
            'returned_level': depth, 'reached_cap': depth >= DEPTH_LIMIT}


def run_cupc(data, nodes, library):
    solver = load_solver(library)
    t0 = time.perf_counter()
    cpu_start = time.process_time()
    graph, depth = cupc_search(data, nodes, solver)
    cpu = time.process_time() - cpu_start
    elapsed = time.perf_counter() - t0
    details = cupc_evidence(graph, depth)
    details.update(fit_cpu_seconds=cpu, fit_cpu_percent_of_one_core=100 * cpu / elapsed)
    return graph.astype(bool), elapsed, details


def load_whydra():
    from whydra.algorithms.graph_core.cuda_graph_batch import run_skeleton
    from whydra.algorithms.graph_core.causal_graph import CausalGraph
    from whydra.algorithms.graph_core.independence_tests import CIT
    from whydra.algorithms.standalone.skeleton import SkeletonDiscovery

    return CausalGraph, CIT, SkeletonDiscovery, run_skeleton


def whydra_search(data, nodes, api):
    CausalGraph, CIT, SkeletonDiscovery, _ = api
    cg = CausalGraph(data.shape[1], nodes, device='cuda')
    cg.set_ind_test(CIT(data, method='fisherz'))
    discovery = SkeletonDiscovery(cg, alpha=0.05, stable=True, n_jobs=1, device='cuda')
    # This is the resident PC skeleton path in the pinned Whydra version. The host
    # epilogue materializes the endpoint matrix required for adjacency-only scoring.
    device_graph, hits, _, fallback = discovery._run_cuda_skeleton(fci=False, to_host=True)
    if fallback is not None:
        raise RuntimeError(f'The frozen graph exceeded the native CUDA skeleton depth at {fallback}')
    discovery._epilogue_from_device(device_graph, hits)
    return cg.G.graph, device_graph


def whydra_evidence(device_graph, run_skeleton):
    tests = getattr(run_skeleton, 'last_n_tests', None)
    depth = getattr(run_skeleton, 'last_depth', None)
    if not device_graph.is_cuda or not tests or tests <= 0 or depth is None:
        raise RuntimeError(f'Missing evidence of a CUDA skeleton search: tests={tests}, depth={depth}')
    return {'device': str(device_graph.device), 'conditioning_cap': None,
            'gpu_tests': int(tests), 'last_depth': int(depth)}


def run_whydra(data, nodes, library):
    import torch
    api = load_whydra()
    t0 = time.perf_counter()
    cpu_start = time.process_time()
    graph, device_graph = whydra_search(data, nodes, api)
    skeleton = graph != 0
    torch.cuda.synchronize()
    cpu = time.process_time() - cpu_start
    elapsed = time.perf_counter() - t0
    details = whydra_evidence(device_graph, api[-1])
    details.update(fit_cpu_seconds=cpu, fit_cpu_percent_of_one_core=100 * cpu / elapsed)
    return skeleton, elapsed, details


def load_case(dataset):
    data = np.load(dataset / 'data.npy', allow_pickle=False)
    recipe = json.loads((dataset / 'recipe.json').read_text())
    nodes = recipe['nodes']
    if (data.shape != (recipe['spec']['rows'], len(nodes)) or len(nodes) < 2
            or len(set(nodes)) != len(nodes) or not np.isfinite(data).all()):
        raise ValueError(f'Input shape, node labels or finite values differ from the frozen recipe: {data.shape}')
    if data.shape[0] <= DEPTH_LIMIT + 3:
        raise ValueError('Insufficient observations for the cuPC Fisher-Z conditioning range')
    data.setflags(write=False)
    return data, nodes


def fit(args):
    data, nodes = load_case(args.dataset)
    if getattr(args, 'timing_mode', None):
        return matched_fit(args, data, nodes)
    random.seed(args.repeat_seed)
    np.random.seed(args.repeat_seed)
    run = {'cupc': run_cupc, 'whydra': run_whydra}[args.worker]
    skeleton, seconds, details = run(data, nodes, args.library)
    if not np.array_equal(skeleton, skeleton.T) or np.any(skeleton.diagonal()):
        raise ValueError('Asymmetric skeleton or nonzero diagonal')
    edges = [[nodes[i], nodes[j]] for i, j in zip(*np.nonzero(np.triu(skeleton, k=1)))]
    row = {'status': 'ok', 'seconds': seconds, 'details': details, 'nodes': nodes, 'edges': edges}
    (args.output / f'{args.worker}.json').write_text(json.dumps(row))


TIMING_PROTOCOL = 'matched-pc-skeleton-v1'
WARMUP_CASE = 'scaling_mixed_n10_seed0'
WARMUP_SHA = '8bef1f0e54de00d0cec1e786c49ba0bc388496dce01d0fcb66bace34b50802f3'
WARMUP_RECIPE_SHA = '937ee066bb47333211d64ef48a4fede537f17cb99cbb42ee986b6a438a6d35b0'
FIT_SCOPE = ('Loaded read-only observations, defensive copy, complete skeleton setup and search, '
             'synchronized host adjacency matrix. Excludes GPU initialization, native library loading, '
             'discarded warmup, graph validation, scoring and file I/O.')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def timing_identity(mode):
    return {'timing_protocol': TIMING_PROTOCOL, 'timing_mode': mode, 'warmups': int(mode == 'warm'),
            'warmup_seed': 0 if mode == 'warm' else None,
            'warmup_dataset': WARMUP_CASE if mode == 'warm' else None,
            'warmup_data_sha256': WARMUP_SHA if mode == 'warm' else None}


def validate_warmup(path):
    if path is None or digest(path / 'data.npy') != WARMUP_SHA or digest(path / 'recipe.json') != WARMUP_RECIPE_SHA:
        raise ValueError('Warm mode requires the frozen paper 10,000 × 10 observations and recipe')


def matched_fit(args, data, nodes):
    import psutil
    import torch
    from whydra.algorithms.graph_core import _cuda

    details = dict(timing_identity(args.timing_mode), fit_scope=FIT_SCOPE, worker_pid=os.getpid(),
                   timing_clock='time.perf_counter', measured_seed=args.repeat_seed,
                   cuda_module_loading=os.environ.get('CUDA_MODULE_LOADING'))
    stage = 'preparation'
    try:
        # Every arm loads the same DLL, Python API and CUDA runtime before any fit.
        solver = load_solver(args.library)
        api = load_whydra()
        torch.cuda.init()
        _cuda.preload()
        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        details.update(cuda_device=device, gpu_name=torch.cuda.get_device_name(device),
                       cuda_runtime_version=str(torch.version.cuda), cupc_binary_sha256=digest(args.library),
                       whydra_cubins_preloaded=True, cupc_dll_loaded=True)
        proc = psutil.Process()

        def search(frozen, labels, seed, measured):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            # Whydra retains Python attributes containing the most recent fit’s counters.
            for key in ('last_n_tests', 'last_depth'):
                vars(api[-1]).pop(key, None)
            torch.cuda.synchronize(device)
            if measured:
                torch.cuda.reset_peak_memory_stats(device)
                details['torch_allocated_before_fit_bytes'] = torch.cuda.memory_allocated(device)
                details['process_rss_before_fit_bytes'] = proc.memory_info().rss
            cpu_start = time.process_time()
            start = time.perf_counter()
            try:
                observations = frozen.copy()
                if args.worker == 'cupc':
                    raw, native = cupc_search(observations, labels, solver)
                else:
                    raw, native = whydra_search(observations, labels, api)
                adjacency = np.not_equal(raw, 0)
            finally:
                # Record elapsed time even when the solver or synchronization raises.
                try:
                    torch.cuda.synchronize(device)
                finally:
                    end = time.perf_counter()
                    cpu = time.process_time() - cpu_start
                    if measured:
                        details.update(fit_start_perf_counter=start, fit_end_perf_counter=end,
                                       attempt_fit_seconds=end - start, fit_cpu_seconds=cpu,
                                       fit_cpu_percent_of_one_core=100 * cpu / (end - start))
                    else:
                        details['warmup_seconds'] = end - start
            if measured:
                details['fit_seconds'] = end - start
                mem = proc.memory_info()
                details.update(process_rss_after_fit_bytes=mem.rss,
                               process_lifetime_peak_rss_bytes=getattr(mem, 'peak_wset', None),
                               rss_scope='Endpoint RSS and OS process-lifetime peak working set through measured return, '
                                         'including imports, CUDA initialization and any discarded warmup.',
                               torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                               torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                               torch_memory_scope='PyTorch allocator on selected device, peak reset just before measured fit. '
                                                  'Native cuPC cudaMalloc buffers are outside this allocator.')
            evidence = cupc_evidence(raw, native) if args.worker == 'cupc' else whydra_evidence(native, api[-1])
            if measured:
                details.update(evidence)
            else:
                details['warmup_dispatch'] = evidence
            if adjacency.shape != (len(labels), len(labels)) or not np.array_equal(adjacency, adjacency.T) or np.any(adjacency.diagonal()):
                raise ValueError('Invalid skeleton shape, symmetry or diagonal')
            return adjacency

        if args.timing_mode == 'warm':
            stage = 'warmup'
            validate_warmup(args.warmup_data)
            warm_data, warm_nodes = load_case(args.warmup_data)
            search(warm_data, warm_nodes, 0, False)
            details['warmup_completed'] = True
            del warm_data, warm_nodes
        else:
            details['warmup_completed'] = False
        gc.collect()
        stage = 'measured_fit'
        skeleton = search(data, nodes, args.repeat_seed, True)
        edges = [[nodes[i], nodes[j]] for i, j in zip(*np.nonzero(np.triu(skeleton, k=1)))]
        row = {'status': 'ok', 'seconds': details['fit_seconds'], 'details': details, 'nodes': nodes, 'edges': edges}
    except Exception as error:
        row = {'status': 'failed', 'stage': stage, 'details': details, 'error': f'{type(error).__name__}: {error}'}
        if 'fit_seconds' in details:
            row['seconds'] = details['fit_seconds']
            if isinstance(error, ValueError):
                row['status'] = 'invalid_graph'
    (args.output / f'{args.worker}.json').write_text(json.dumps(row, allow_nan=False))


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
    parser.add_argument('--timing-mode', choices=['cold', 'warm'], help='Matched fresh-worker timing protocol')
    parser.add_argument('--warmup-data', type=Path, help='Pinned scaling_mixed_n10_seed0 case directory')
    args = parser.parse_args()
    if args.timing_mode == 'warm':
        validate_warmup(args.warmup_data)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        fit(args)
        return
    records = {}
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if args.timing_mode:
        env['CUDA_MODULE_LOADING'] = 'EAGER'
    arm_order = ['cupc', 'whydra']
    if args.timing_mode and (args.repeat_seed + int(args.timing_mode == 'warm')) % 2:
        arm_order.reverse()
    for worker in arm_order:
        cmd = [sys.executable, __file__, '--dataset', str(args.dataset), '--library', str(args.library),
               '--output', str(args.output), '--repeat-seed', str(args.repeat_seed), '--worker', worker]
        if args.timing_mode:
            cmd.extend(['--timing-mode', args.timing_mode])
        if args.timing_mode == 'warm':
            cmd.extend(['--warmup-data', str(args.warmup_data)])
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
    if args.timing_mode:
        result.update(timing_identity(args.timing_mode), scope=FIT_SCOPE, arm_order=arm_order)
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
