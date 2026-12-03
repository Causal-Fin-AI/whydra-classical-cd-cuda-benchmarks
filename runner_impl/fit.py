"""One fresh Python library fit with the classical adapters and Windows-compatible accounting."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import random
import time
import traceback

from portable import benchmark_path, read


def execute(root, request):
    if "timing_mode" in request:
        from matched_fit import execute as matched_execute
        return matched_execute(root, request)
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits

    from adapters import run
    from graphs import canonical_graph, graph_hash

    library = request["library"]
    if library.startswith("whydra-"):
        import whydra
        if not Path(whydra.__file__).resolve().is_relative_to(root / "whydra"):
            raise RuntimeError(f"Unexpected Whydra checkout: {whydra.__file__}")
        request = dict(request, library="whydra")

    if library == "tetrad" and os.name == "nt":
        from tetrad_import import register
        register()

    if library == "whydra-cuda":
        from adapters import whydra as whydra_adapter
        from cuda_fit import execute as cuda_execute
        whydra_adapter.execute = cuda_execute

    random.seed(request["seed"])
    np.random.seed(request["seed"])
    started = time.time()
    with threadpool_limits(limits=1):
        if library == "andrey-cuda":
            from andrey_cuda import run as andrey_cuda_run
            result = andrey_cuda_run(request, run)
        else:
            result = run(request)
        result["threadpools"] = threadpool_info()
    result.update(status="ok", started_at_unix=started, finished_at_unix=time.time())
    if library == "whydra-cuda":
        result["details"]["native_backend"] = "CUDA"
    names = {dist.metadata["Name"] for dist in importlib.metadata.distributions()} - {None}
    result["packages"] = {name: importlib.metadata.version(name) for name in sorted(names)}
    try:
        result["graph"] = canonical_graph(result["graph"])
        result["graph_hash"] = graph_hash(result["graph"])
    except (ValueError, KeyError, TypeError) as error:
        result.update(status="invalid_graph", stage="graph_validation", error=str(error))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    benchmark_path(root)
    from common import atomic_json
    try:
        result = execute(root, read(args.request))
    except ImportError as error:
        traceback.print_exc()
        result = dict(status="missing_dependency", error=str(error))
    except Exception as error:
        traceback.print_exc()
        result = dict(status="unsupported" if type(error).__name__ == "UnsupportedConfiguration" else "failed",
                      error=f"{type(error).__name__}: {error}")
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
