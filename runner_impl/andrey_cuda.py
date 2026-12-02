"""Run classical PC/FCI with Andrey 0.14.0 CUDA correlation and CPU Fisher–Z.

Andrey also offers GPU CI implementations for other test statistics. The paper
comparison requires Fisher–Z, so this adapter retains the NumPy CI path.
"""

from collections import Counter
from importlib.metadata import version


BACKEND_LABEL = 'CUDA correlation; NumPy Fisher-Z conditional tests on CPU'


def run(request, classical_run):
    import andrey
    import torch
    from andrey.core.backend import dispatch_stats, worker_count

    if version('andrey-core') != '0.14.0':
        raise ValueError('This adapter verifies the Andrey 0.14.0 dispatch contract')
    if request['algorithm'] not in {'PC', 'FCI'} or request['n_jobs'] != 1:
        raise ValueError('The Andrey CUDA comparison supports one-worker PC and FCI')
    if request.get('parameters', {}).get('ci_test', 'fisherz') != 'fisherz':
        raise ValueError('This comparison requires the classical Fisher-Z statistic')
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA device is available for Andrey correlation')
    torch.cuda.init()
    device = torch.cuda.current_device()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before_bytes = torch.cuda.memory_allocated(device)
    before = Counter(dispatch_stats())
    # This public context is more specific than the CPU adapter's process env.
    # Reuse its exact settings, DataFrame labels, native export, and timer. Its
    # corrcoef path copies the GPU result to NumPy synchronously during the fit.
    with andrey.config(backend='cuda', n_jobs=1, tie_break='position'):
        if worker_count() != 1:
            raise RuntimeError('Andrey did not resolve a single worker')
        result = classical_run(dict(request, library='andrey'))
    torch.cuda.synchronize(device)
    dispatch = Counter(dispatch_stats()) - before
    if dispatch['corrcoef', 'cuda'] <= 0 or dispatch['corrcoef', 'numpy'] > 0:
        raise RuntimeError(f'No exclusive CUDA correlation dispatch in timed fit: {dict(dispatch)!r}')
    result['details'].update({
        'backend': 'cuda', 'native_backend': BACKEND_LABEL,
        'execution': {'actual_backend': 'CUDA correlation with CPU Fisher-Z',
                      'configured_n_jobs': 1, 'dispatch_counts': {f'{op}|{backend}': count
                                                                  for (op, backend), count in dispatch.items()}},
        'cuda_device': device, 'gpu_name': torch.cuda.get_device_name(device),
        'gpu_compute_capability': list(torch.cuda.get_device_capability(device)),
        'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'torch_peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
        'torch_allocated_before_fit_bytes': before_bytes,
        'torch_memory_scope': 'PyTorch caching allocator, selected device, includes graph conversion',
    })
    return result
