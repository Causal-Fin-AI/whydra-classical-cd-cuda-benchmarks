"""Single-process Whydra CUDA adapter for the pinned classical benchmark."""

from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def _observe_search(algorithm):
    """Read the fit's CUDA counters from the pinned implementation."""
    counts = {}
    if algorithm == "RAI":
        from whydra.algorithms.graph_core import cpu_cuda_rai_bridge as bridge

        write_back = bridge._write_back_causal_graph

        def capture(graph, learner):
            counts.update(learner.stats)
            return write_back(graph, learner)

        # The public wrapper discards the learner after this single final call.
        with patch.object(bridge, "_write_back_causal_graph", capture):
            yield counts
    else:
        from whydra.algorithms.graph_core.cuda_graph_batch import run_skeleton

        # The library populates these counters on every completed CUDA search.
        # Clear prior measurements in case a caller reuses its worker.
        vars(run_skeleton).pop("last_n_tests", None)
        vars(run_skeleton).pop("last_depth", None)
        yield counts
        counts["skeleton_gpu_search_tests"] = getattr(run_skeleton, "last_n_tests", None)
        counts["skeleton_last_depth"] = getattr(run_skeleton, "last_depth", None)


def execute(request, data, nodes, parameters):
    import torch
    from adapters.conversion import from_endpoints, save_native_matrix, timed
    from adapters.whydra import IMPLEMENTATIONS
    from whydra import __version__
    from whydra.algorithms import create_standalone_algorithm
    from whydra.algorithms.graph_core import _cuda
    from whydra.algorithms.graph_core.native_fisher import NATIVE_AVAILABLE, NATIVE_MATH_COMPATIBLE
    from whydra.algorithms.standalone.profiler import profiler

    algorithm = request["algorithm"]
    if algorithm not in {"PC", "FCI", "RAI"} or request["n_jobs"] != 1:
        raise ValueError("This CUDA study supports single-worker PC, FCI and RAI")
    if parameters["ci_test"] != "fisherz":
        raise ValueError("The frozen layered study specifies Fisher-Z")

    if not torch.cuda.is_available():
        raise RuntimeError("The worker has no available CUDA device")
    # This imports and checks the compiled cubins on the selected device. No
    # data-dependent warmup is run and no model is created before the timer.
    _cuda.preload()
    device = torch.cuda.current_device()
    options = dict(alpha=parameters["alpha"], indep_test="fisherz", device="cuda",
                   n_jobs=1, verbose=False, show_progress=False)
    if parameters["max_cond_vars"] is not None:
        options["max_cond_set_size"] = parameters["max_cond_vars"]
    if algorithm == "PC":
        options.update(stable=True, uc_rule=0, uc_priority=2)
    if algorithm == "RAI":
        from whydra.algorithms.graph_core import _whydra_rai_host  # noqa: F401

    def fit():
        model = create_standalone_algorithm(IMPLEMENTATIONS[algorithm], **options)
        result = model.run(data.copy())
        torch.cuda.synchronize(device)
        return result

    profiler.clear()
    with _observe_search(algorithm) as counts:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        allocated_before = torch.cuda.memory_allocated(device)
        native, measurement = timed(fit)
    peak = torch.cuda.max_memory_allocated(device)
    gpu_tests = counts.get("gpu_tests" if algorithm == "RAI" else "skeleton_gpu_search_tests")
    if gpu_tests is None or peak <= allocated_before or (gpu_tests == 0 and algorithm != "RAI"):
        raise RuntimeError(f"No CUDA search work observed for {algorithm}: counts={counts}, "
                           f"allocated_before={allocated_before}, peak={peak}")
    # Small RAI graphs can send every CI test through the learner's CPU replay.
    backend = "cuda" if gpu_tests else "cuda_initialized_cpu_ci"

    kind = "pag" if algorithm == "FCI" else "cpdag"
    save_native_matrix(request, native.graph, nodes, measurement,
                       "Whydra column endpoint: -1 tail, 1 arrow, 2 circle")
    graph = from_endpoints(native.graph, nodes, kind, {-1: "tail", 1: "arrow", 2: "circle"}, "column")
    metadata = native.metadata
    return {
        **measurement, "graph": graph,
        "details": {
            "version": __version__, "implementation": IMPLEMENTATIONS[algorithm],
            "resolved_options": options, "native_backend": "Whydra CUDA",
            "execution": {"actual_backend": backend, "scope": "observed Whydra CUDA learner dispatch",
                          "configured_n_jobs": 1, "cuda_search_counts": counts},
            "host_dispatch": metadata.get("execution"), "requested_jobs": 1,
            "seed": request.get("seed"), "parameters": parameters, "warmups": 0,
            "cuda_fit_scope": "Model construction, data copy, one complete search and CUDA synchronization. "
                         "Excludes file reads, imports, CUDA context initialization and cubin preload.",
            "torch_peak_allocated_bytes": peak,
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "torch_allocated_before_fit_bytes": allocated_before,
            "torch_memory_scope": "PyTorch caching allocator, selected device, timed fit",
            "cuda_device": device, "gpu_name": torch.cuda.get_device_name(device),
            "gpu_compute_capability": list(torch.cuda.get_device_capability(device)),
            "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
            "native_fisher_available": NATIVE_AVAILABLE, "native_math_compatible": NATIVE_MATH_COMPATIBLE,
            "ci_computations": metadata.get("ci_computations"), "ci_cache_hits": metadata.get("ci_cache_hits"),
            "native_profiler_enabled": profiler.enabled, "native_profile": list(profiler.records),
            "ci_tests": None, "ci_counter_note": "Backend-specific counters cover different search phases.",
        },
    }
