"""Run cold and warmed CUDA graph and skeleton fits in distinct processes, serially on one device."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

from run_paper import exclusive, process_identity, still_running, wait_for_worker
from run_size_sweep import study_environment
from portable import executable, read
from stage_paper_inputs import MANIFEST_SHA

HERE = Path(__file__).resolve().parent
MODES = ("cold", "warm")
SIZES = (10, 50, 100, 150, 500, 250)


def ordered_modes(seed, index):
    return MODES if (seed + index) % 2 == 0 else MODES[::-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--cpu", type=int, default=2, help="Logical CPU for the coordinator and all descendants")
    args = parser.parse_args()
    root, data, out = [p.resolve() for p in (args.root, args.data, args.output)]
    if hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Frozen mixed-paper manifest identity differs")
    if out == root or out.is_relative_to(data) or out.is_relative_to(root / "results"):
        raise ValueError("Choose a dedicated matched study directory")
    process = psutil.Process()
    if args.cpu not in process.cpu_affinity():
        raise ValueError(f"Requested CPU {args.cpu} is absent from process affinity")
    process.cpu_affinity([args.cpu])
    out.mkdir(parents=True, exist_ok=True)
    cfg = read(root / "interpreters.json")
    python = executable(root, cfg, "whydra-cuda")
    for lib in ("whydra-cuda", "andrey-cuda", "metrics", "tetrad"):
        path = executable(root, cfg, lib)
        if not path or not path.is_file():
            raise FileNotFoundError(f"Missing interpreter for {lib}")
    case, = [c for c in read(data/"manifest.json")["cases"] if c["variables"] == 10]
    env = study_environment(root)
    env["CUDA_MODULE_LOADING"] = "EAGER"
    env["WHYDRA_GPU_GATE_ROOT"] = str(out / "gpu-isolation")
    epoch = out / "gpu-isolation" / "protocol.json"
    guard_hash = hashlib.sha256((root / "runner_impl/gpu_isolation.py").read_bytes()).hexdigest()
    implementation = epoch.with_name("implementation.json")
    if not epoch.exists():
        if any((out/mode).exists() for mode in MODES):
            raise ValueError("This output predates the GPU isolation policy. Choose a new output directory.")
        from gpu_isolation import IDLE_LIMIT, IDLE_SAMPLES, POST_SAMPLES, EXTERNAL_LIMIT, EXTERNAL_SPIKE, UNATTRIBUTED_LIMIT
        epoch.parent.mkdir(exist_ok=True)
        epoch.write_text(json.dumps(dict(preflight_limit_percent=IDLE_LIMIT, preflight_consecutive_samples=IDLE_SAMPLES,
            postflight_samples=POST_SAMPLES, external_streak_percent=EXTERNAL_LIMIT, external_streak_seconds=3,
            external_single_sample_percent=EXTERNAL_SPIKE, unattributed_board_percent=UNATTRIBUTED_LIMIT,
            tick_seconds=1, trial_scope="one full worker or both paired skeleton workers", source="NVML board and process SM activity"),
            indent=2), encoding="utf-8")
        implementation.write_text(json.dumps(dict(guard_sha256=guard_hash, worker_cpu=args.cpu,
            missing_live_samples=2, unattributed_live_samples=6, post_settle_seconds=1.3,
            max_driver_sample_age_seconds=2.5, max_future_sample_seconds=1,
            detector_version=2, max_heartbeat_gap_seconds=6.0, max_wall_monotonic_disagreement_seconds=1.0,
            driver_acquisition_timeout_seconds=2.0,
            conservative_postflight="Board >15% after settle excludes even if this may reflect residual own GPU activity."),
            indent=2), encoding="utf-8")
    elif not implementation.exists() or read(implementation).get("guard_sha256") != guard_hash or read(implementation).get("worker_cpu") != args.cpu:
        raise ValueError("The GPU isolation source or CPU pin differs from this epoch. Choose a new output directory.")
    queue = out / "queue-status.json"
    proc_id = process_identity(os.getpid())
    def status(state, phase, **extra):
        tmp = queue.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(state=state, phase=phase, updated_at_unix=time.time(), coordinator=proc_id,
            output=str(out), cpu_affinity=process.cpu_affinity(), dataset_manifest_sha256=MANIFEST_SHA, **extra), indent=2), encoding="utf-8")
        tmp.replace(queue)
        print(time.asctime(), state, phase, flush=True)
    def step(name, command):
        child = subprocess.Popen(command, env=env, cwd=root)
        identity = process_identity(child.pid)
        status("running", name, child=identity)
        rc = child.wait()
        if rc:
            status("failed", name, returncode=rc)
            raise subprocess.CalledProcessError(rc, command)
    def sweep(mode, phase, *flags):
        command = [str(python), "-u", str(root/"run_size_sweep.py"), "--root", str(root), "--data", str(data),
                   "--output", str(out/mode), "--timing-mode", mode, "--manifest-sha256", MANIFEST_SHA, "--phase", phase, *flags]
        step(f"{mode} {phase} {' '.join(map(str, flags))}", list(map(str, command)))
    with ExitStack() as locks:
        locks.enter_context(exclusive(out / "matched.lock"))
        if queue.exists() and still_running(read(queue).get("child")):
            raise RuntimeError("The previous measured job still owns its child process")
        locks.enter_context(wait_for_worker(root, out, args.wait, lambda m: status("queued",m)))
        for index, n in enumerate(SIZES):
            for seed in range(5):
                for mode in ordered_modes(seed,index):
                    algos = ["--algorithms","PC","FCI"] if n == 250 else []
                    sweep(mode, "initial", "--no-score", "--sizes", n, "--repeat-seeds", seed, *algos)
        for seed in range(5):
            for mode in ordered_modes(seed,1):
                step(f"{mode} paired skeletons repeat {seed}", [str(python), "-u", str(root/"runner_impl/skeletons.py"),
                    "--root", str(root), "--data", str(data), "--output", str(out/mode), "--manifest-sha256", MANIFEST_SHA,
                    "--timing-mode", mode, "--warmup-data", str(data/case["path"]), "--repeat-seeds", str(seed)])
        # Score all ordinary fits before starting the historically long RAI-250 pairs.
        for mode in MODES:
            sweep(mode, "initial", "--score-only")
        for mode in MODES:
            sweep(mode, "initial", "--no-score", "--sizes", 250, "--algorithms", "RAI")
        for mode in MODES:
            sweep(mode, "initial", "--score-only")
        for mode in MODES:
            sweep(mode, "retry", "--no-score", "--algorithms", "PC","FCI")
            sweep(mode, "retry", "--no-score", "--algorithms", "RAI", "--sizes", 10,50,100,150,500)
        for mode in MODES:
            sweep(mode, "retry", "--no-score", "--algorithms", "RAI", "--sizes", 250)
            sweep(mode, "retry", "--score-only")
        status("finished", "All timing modes and phases complete")


if __name__ == "__main__":
    main()
