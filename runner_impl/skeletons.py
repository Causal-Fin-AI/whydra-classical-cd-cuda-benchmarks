"""Run paired, isolated cuPC-S and Whydra CUDA skeleton fits on a SHA-256-verified classical manifest."""
import argparse
import os
from pathlib import Path
import subprocess
import time

import psutil

from portable import DEFAULT_ROOT, MANIFEST_SHA, benchmark_path, executable, fit_environment, locked, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, help="Classical dataset root containing manifest.json")
    parser.add_argument("--output", type=Path, help="Results directory containing the skeleton/ output tree")
    parser.add_argument("--manifest-sha256", default=MANIFEST_SHA, help="Expected SHA-256 of the dataset manifest")
    parser.add_argument("--repeat-seeds", type=int, nargs="+", help="Algorithm seeds; stores one paired result per seed")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--library", type=Path, help="Prebuilt cuPC-S shared library")
    parser.add_argument("--metrics-source", type=Path, help="Pinned source directory containing whydra_metrics/")
    parser.add_argument("--timing-mode", choices=["cold", "warm"], help="Use the paired fit timing protocol in a separate output root")
    parser.add_argument("--warmup-data", type=Path, help="Frozen 10,000 × 10 mixed case directory for warm mode")
    args = parser.parse_args()
    root = args.root.resolve()
    benchmark_path(root)
    from common import file_hash, inside
    config = read(root / "interpreters.json")
    python = executable(root, config, "whydra-cuda")
    binary = args.library or executable(root, config, "cupc") or root / "baseline_impl" / (
        "Skeleton.dll" if os.name == "nt" else "Skeleton.so")
    binary = binary.resolve()
    if not (python and python.is_file() and binary.is_file()):
        parser.error("Provide the Whydra CUDA interpreter and compiled cuPC-S shared library.")
    data = (args.data or root / "datasets").resolve()
    output = (args.output or root / "results").resolve()
    if file_hash(data / "manifest.json") != args.manifest_sha256:
        raise ValueError("Classical dataset manifest checksum mismatch.")
    timing_args = ["--timing-mode", args.timing_mode] if args.timing_mode else []
    if args.timing_mode == "warm":
        if args.warmup_data is None:
            parser.error("--timing-mode warm requires --warmup-data")
        warmup = args.warmup_data.resolve()
        matches = [case for case in read(data / "manifest.json")["cases"] if case["id"] == "scaling_mixed_n10_seed0"]
        if len(matches) != 1 or warmup != inside(data, matches[0]["path"]).resolve():
            parser.error("--warmup-data must point at the mixed seed-zero 10-node case in this manifest")
        for name in ("data.npy", "recipe.json"):
            if file_hash(warmup / name) != matches[0]["files"][name]:
                raise ValueError(f"Warmup case checksum mismatch: {name}")
        timing_args += ["--warmup-data", str(warmup)]
    seeds = args.repeat_seeds if args.repeat_seeds is not None else [0]
    if len(set(seeds)) != len(seeds) or not all(0 <= seed < 2**32 for seed in seeds):
        parser.error("Repeat seeds must be distinct unsigned 32-bit integers")
    env = fit_environment(root, "whydra-cuda", None)
    if args.metrics_source:
        env["PYTHONPATH"] += os.pathsep + str(args.metrics_source.resolve())
    script = root / "baseline_impl" / "compare_skeleton.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    # Children inherit this affinity throughout both arms of every paired fit.
    process = psutil.Process()
    if hasattr(process, "cpu_affinity"):
        process.cpu_affinity([process.cpu_affinity()[0]])
    # Share the device lock with the layered runner and the end-to-end size sweep.
    with locked(root / "results/launcher.lock"):
        for case in read(data / "manifest.json")["cases"]:
            dataset = inside(data, case["path"])
            for name in ("data.npy", "recipe.json", "truth_cpdag.json"):
                if file_hash(dataset / name) != case["files"][name]:
                    raise ValueError(f"Dataset checksum mismatch: {case['id']}/{name}")
            for seed in seeds:
                relative = Path(case["id"])
                if args.repeat_seeds is not None:
                    relative /= f"repeat-{seed}"
                folder = inside(output / "skeleton", relative)
                receipt = folder / "comparison.json"
                if receipt.exists():
                    previous = read(receipt)
                    if (previous.get("data_sha256") != case["files"]["data.npy"]
                            or previous.get("repeat_seed", 0) != seed
                            or previous.get("timing_mode") != args.timing_mode
                            or (args.timing_mode and previous.get("timing_protocol") != "matched-pc-skeleton-v1")):
                        raise ValueError(f"Existing comparison uses different data, repeat seed or timing protocol: {folder}")
                    success = all(row["status"] == "ok" for row in previous["records"].values())
                    if success or not args.retry_failed:
                        print(f"Recorded {relative}", flush=True)
                        continue
                if folder.exists():
                    archive = output / "skeleton-attempts" / relative / str(time.time_ns())
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    folder.rename(archive)
                def perform(directory, gate=None):
                    command = [str(python), str(script), "--dataset", str(dataset), "--library", str(binary),
                        "--output", str(directory), "--repeat-seed", str(seed), *timing_args]
                    if gate is None:
                        subprocess.run(command, cwd=root, env=env, check=True)
                    else:
                        from gpu_isolation import watch
                        watch(command, root, env, gate)
                if args.timing_mode and os.environ.get("WHYDRA_GPU_GATE_ROOT"):
                    from gpu_isolation import guarded
                    guarded(Path(os.environ["WHYDRA_GPU_GATE_ROOT"]), f"{args.timing_mode}/skeleton/{relative.as_posix()}",
                            folder, perform)
                else:
                    perform(folder)
                rows = read(receipt)["records"]
                print(relative, {name: row["status"] for name, row in rows.items()}, flush=True)


if __name__ == "__main__":
    main()
