"""Run the historical cuPC-S/Whydra CUDA skeleton comparison on all five frozen inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import time

from portable import DEFAULT_ROOT, MANIFEST_SHA, benchmark_path, executable, fit_environment, locked, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--library", type=Path, help="Prebuilt cuPC-S shared library")
    parser.add_argument("--metrics-source", type=Path, help="Pinned source directory containing whydra_metrics/")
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
    data = root / "datasets"
    if file_hash(data / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Frozen layered dataset manifest checksum mismatch.")
    env = fit_environment(root, "whydra-cuda", None)
    if args.metrics_source:
        env["PYTHONPATH"] += os.pathsep + str(args.metrics_source.resolve())
    script = root / "baseline_impl" / "compare_skeleton.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    with locked(root / "results/launcher.lock"):
        for case in read(data / "manifest.json")["cases"]:
            dataset = inside(data, case["path"])
            for name in ("data.npy", "recipe.json", "truth_cpdag.json"):
                if file_hash(dataset / name) != case["files"][name]:
                    raise ValueError(f"Dataset checksum mismatch: {case['id']}/{name}")
            folder = root / "results/skeleton" / case["id"]
            receipt = folder / "comparison.json"
            if receipt.exists():
                success = all(row["status"] == "ok" for row in read(receipt)["records"].values())
                if success or not args.retry_failed:
                    print(f"Recorded {case['id']}", flush=True)
                    continue
            if folder.exists():
                archive = root / "results/skeleton-attempts" / case["id"] / str(time.time_ns())
                archive.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(archive)
            subprocess.run([str(python), str(script), "--dataset", str(dataset), "--library", str(binary),
                            "--output", str(folder)], cwd=root, env=env, check=True)
            rows = read(receipt)["records"]
            print(case["id"], {name: row["status"] for name, row in rows.items()}, flush=True)


if __name__ == "__main__":
    main()
