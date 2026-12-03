"""Fresh-process, matched cold/warm timing for native CUDA graph discovery."""
from collections import Counter
from contextlib import contextmanager, nullcontext
import gc
from importlib.metadata import version
import os
from pathlib import Path
import random
import time
import traceback

PROTOCOL = "loaded numeric observations -> defensive copy, new model, native fit, owned host endpoint matrix, CUDA synchronize"
MARKS = {"whydra-cuda": ({-1: "tail", 1: "arrow", 2: "circle"}, "column"),
         "andrey-cuda": ({1: "tail", 2: "arrow", 3: "circle"}, "row")}


def prepare(library, algorithm, parameters, root):
    """Import dependencies and initialize the native implementation without fitting a model."""
    import numpy as np
    if library == "whydra-cuda":
        import whydra
        from adapters.whydra import IMPLEMENTATIONS
        from cuda_fit import _observe_search
        from whydra.algorithms import create_standalone_algorithm
        from whydra.algorithms.graph_core import _cuda
        from whydra.algorithms.standalone.profiler import profiler
        if not Path(whydra.__file__).resolve().is_relative_to((root / "whydra").resolve()):
            raise RuntimeError(f"Unexpected Whydra checkout: {whydra.__file__}")
        _cuda.preload()
        if algorithm == "RAI":
            from whydra.algorithms.graph_core import _whydra_rai_host  # noqa: F401
        options = dict(alpha=parameters["alpha"], indep_test="fisherz", device="cuda",
                       n_jobs=1, verbose=False, show_progress=False)
        if parameters["max_cond_vars"] is not None:
            options["max_cond_set_size"] = parameters["max_cond_vars"]
        if algorithm == "PC":
            options.update(stable=True, uc_rule=0, uc_priority=2)
        def search(data, nodes, seed):
            model = create_standalone_algorithm(IMPLEMENTATIONS[algorithm], **options)
            native = model.run(data)
            return np.array(native.graph, copy=True, order="C"), nodes
        def observer():
            profiler.clear()
            return _observe_search(algorithm)
        return search, observer, nullcontext(), {"version": whydra.__version__, "implementation": IMPLEMENTATIONS[algorithm],
                                                "resolved_options": options}
    import andrey
    import pandas as pd
    from andrey.core.backend import dispatch_stats, worker_count
    if version("andrey-core") != "0.14.0":
        raise RuntimeError("The matched protocol requires andrey-core 0.14.0")
    options = dict(alpha=parameters["alpha"], indep_test="fisherz", max_depth=parameters["max_cond_vars"],
                   collider_rule="sepsets")
    if algorithm == "PC":
        options["collider_order"] = "column"
    else:
        options["possible_dsep"] = parameters.get("possible_dsep", "fast")
    function = {"PC": andrey.pc, "FCI": andrey.fci}[algorithm]
    def search(data, nodes, seed):
        native = function(pd.DataFrame(data, columns=nodes), seed=seed, **options)
        return np.array(native.structure.to_numpy(), copy=True, order="C"), list(native.structure.labels)
    @contextmanager
    def observer():
        if worker_count() != 1:
            raise RuntimeError("Andrey requires one worker")
        before = Counter(dispatch_stats())
        counts = {}
        try:
            yield counts
        finally:
            counts.update({f"{op}|{backend}": n for (op, backend), n in (Counter(dispatch_stats())-before).items()})
    return search, observer, andrey.config(backend="cuda", n_jobs=1, tie_break="position"), {
        "version": version("andrey-core"), "implementation": f"andrey.{algorithm.lower()}", "resolved_options": options}


def measured(search, observer, torch, data, nodes, seed):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.cuda.current_device()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated = torch.cuda.memory_allocated(device)
    error = None
    matrix = labels = None
    with observer() as counts:
        started_unix = time.time()
        start_cpu = time.process_time()
        start = time.perf_counter()
        try:
            matrix, labels = search(data.copy(), nodes, seed)
        except Exception as exc:
            error = exc
        try:
            torch.cuda.synchronize(device)
        except Exception as exc:
            error = error or exc
        stop = time.perf_counter()
        cpu_seconds = time.process_time() - start_cpu
        ended_unix = time.time()
    timing = dict(attempt_fit_seconds=stop-start, fit_started_at_unix=started_unix, fit_ended_at_unix=ended_unix)
    details = dict(fit_start_perf_counter=start, fit_end_perf_counter=stop, fit_cpu_seconds=cpu_seconds,
        fit_cpu_percent_of_one_core=100*cpu_seconds/(stop-start), torch_allocated_before_fit_bytes=allocated,
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device), cuda_counts=counts)
    if error is not None:
        traceback.print_exception(type(error), error, error.__traceback__)
        return None, None, timing, details, f"{type(error).__name__}: {error}"
    timing["fit_seconds"] = stop-start
    return matrix, labels, timing, details, None


def load_data(request_path, nodes):
    import numpy as np
    data = np.load(request_path, allow_pickle=False)
    if data.ndim != 2 or data.shape[1] != len(nodes) or len(set(nodes)) != len(nodes) or not np.isfinite(data).all():
        raise ValueError(f"Invalid observation shape, labels or values: {request_path}")
    data.setflags(write=False)
    return data


def dispatch(library, algorithm, details):
    counts = details["cuda_counts"]
    if library == "andrey-cuda":
        return "CUDA correlation with CPU Fisher-Z", counts.get("corrcoef|cuda", 0) > 0 and not counts.get("corrcoef|numpy", 0)
    tests = counts.get("gpu_tests" if algorithm == "RAI" else "skeleton_gpu_search_tests")
    backend = "cuda" if tests else "cuda_initialized_cpu_ci"
    verified = (tests is not None and (tests > 0 or algorithm == "RAI")
                and details["torch_peak_allocated_bytes"] > details["torch_allocated_before_fit_bytes"])
    return backend, verified


def execute(root, request):
    import torch
    import psutil
    from adapters import validate_request
    from adapters.conversion import from_endpoints, save_native_matrix
    from common import file_hash
    from graphs import canonical_graph, graph_hash
    from threadpoolctl import threadpool_limits

    mode, lib, algo = (request[key] for key in ("timing_mode", "library", "algorithm"))
    if mode not in {"cold","warm"} or lib not in MARKS or request["n_jobs"] != 1:
        raise ValueError("Invalid matched timing request")
    source = lib.split("-")[0]
    params = validate_request(dict(request,library=source))
    if params["ci_test"] != "fisherz" or not torch.cuda.is_available():
        raise ValueError("The matched study requires CUDA and Fisher-Z")
    torch.cuda.init()
    data = load_data(request["data_path"], request["nodes"])
    details = dict(timing_mode=mode, timing_protocol=PROTOCOL, warmups=0, warmup_seed=None,
                   warmup_data_sha256=None, pid=os.getpid(), target_seed=request["seed"],
                   cpu_affinity=psutil.Process().cpu_affinity(), cuda_module_loading=os.environ.get("CUDA_MODULE_LOADING"),
                   gpu_name=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                   torch_cuda_version=torch.version.cuda, torch_memory_scope="selected CUDA device, PyTorch allocator, measured interval")
    with threadpool_limits(limits=1):
        search, observer, context, setup = prepare(lib,algo,params,root)
        details.update(setup)
        with context:
            if mode == "warm":
                warm_path = request["warmup_path"]
                if file_hash(Path(warm_path)) != request["warmup_data_sha256"]:
                    raise ValueError("Warm-up observation checksum mismatch")
                warm = load_data(warm_path, request["warmup_nodes"])
                if warm.shape != (10_000,10):
                    raise ValueError(f"Unexpected 10-node warm-up dimensions: {warm.shape}")
                wm, _, wt, ws, error = measured(search,observer,torch,warm,request["warmup_nodes"],0)
                _, warm_verified = dispatch(lib, algo, ws)
                if error or wm is None or not warm_verified:
                    return {"status":"failed","stage":"warmup","error":error or "Native warm-up matrix or CUDA dispatch was unavailable",
                            "details":details,"warmup_attempt_seconds":wt["attempt_fit_seconds"]}
                details.update(warmups=1, warmup_seed=0, warmup_data_sha256=request["warmup_data_sha256"],
                               warmup_dataset=request["warmup_dataset_id"], warmup_seconds=wt["fit_seconds"],
                               warmup_cuda_counts=ws["cuda_counts"])
                del wm, warm
            gc.collect()
            matrix, labels, timing, fit_details, error = measured(search,observer,torch,data,request["nodes"],request["seed"])
    details.update(fit_details)
    result = dict(timing, details=details)
    if error:
        return dict(result, status="failed", stage="measured_fit", error=error)
    counts = fit_details["cuda_counts"]
    backend, verified = dispatch(lib, algo, details)
    details["execution"] = {"actual_backend":backend,"verified":verified,"counts":counts}
    if not verified:
        return dict(result,status="failed",stage="dispatch_verification",error=f"Unexpected CUDA dispatch: {counts}")
    marks, orientation = MARKS[lib]
    save_native_matrix(request,matrix,labels,timing,f"{source} endpoint at {orientation}: {marks}")
    try:
        if list(labels)!=request["nodes"]:
            raise ValueError("Native output labels differ from the frozen input")
        graph=canonical_graph(from_endpoints(matrix,labels,"pag" if algo=="FCI" else "cpdag",marks,orientation))
        return dict(result,status="ok",graph=graph,graph_hash=graph_hash(graph))
    except (ValueError, KeyError, TypeError) as exc:
        return dict(result,status="invalid_graph",stage="graph_validation",error=f"{type(exc).__name__}: {exc}")
