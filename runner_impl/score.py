"""Apply the pinned classical collector with native Windows locking and CUDA memory accounting."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import types

from portable import DEFAULT_ROOT, acquire, benchmark_path, executable, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--runs", type=Path, help="Override the run directory")
    parser.add_argument("--data", type=Path, help="Override the dataset directory")
    parser.add_argument("--output", type=Path, help="Override the metrics directory")
    parser.add_argument("--metrics", choices=["all", "structural"], default="all")
    args = parser.parse_args()
    root = args.root.resolve()
    benchmark_path(root)
    if os.name == "nt":
        # The collector only uses fcntl for a nonblocking exclusive lock on its output.
        shim = types.ModuleType("fcntl")
        shim.LOCK_EX, shim.LOCK_NB = 2, 4
        shim.flock = lambda stream, flags: acquire(stream)
        sys.modules["fcntl"] = shim

    import collect_metrics

    original_resources = collect_metrics.resource_metrics
    original_identity = collect_metrics.evaluator_identity

    def resources(record, directory):
        values = original_resources(record, directory)
        if record["task"]["library"] in {"whydra-cuda", "andrey-cuda"}:
            result = record.get("result", {})
            if result.get("status", "not_run") == "not_run":
                return values
            device = result.get("resources", {}).get("peak_accelerator_mib")
            values["peak_accelerator_mib"] = device or {
                "value": None, "status": "missing_input", "source": "NVML compute-process snapshots",
                "reason": "No process-attributable GPU memory sample was available for this attempt."}
        return values

    def identity():
        value = original_identity()
        value["portable_collector_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return value

    collect_metrics.resource_metrics = resources
    collect_metrics.evaluator_identity = identity
    # Match the classical CLI defaults while preserving a POSIX virtualenv's interpreter symlink.
    options = dict(max_orientations=100_000, max_path_visits=100_000,
                   metric_timeout_seconds=60, structural_only=args.metrics == "structural")
    checker = executable(root, read(root / "interpreters.json"), "tetrad")
    if checker and checker.is_file() and args.metrics == "all":
        options["pag_python"] = str(checker)
    destination = args.output or root / "metrics"
    report = collect_metrics.collect([args.runs or root / "results"], args.data or root / "datasets", destination,
                                     options=options, bootstrap=collect_metrics.Bootstrap(samples=5000))
    print(f"Scored {len(report['attempts'])} attempt rows in {destination}")


if __name__ == "__main__":
    main()
