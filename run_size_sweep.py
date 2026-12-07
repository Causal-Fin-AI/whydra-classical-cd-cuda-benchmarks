"""Run the mixed-size CUDA paper comparison in a separate output directory.

The data directory contains the classical manifest.json and its case folders.
Optional manifest-wide or per-case repeat_seeds default to [0, 1, 2, 3, 4].
Optional per-case algorithms restrict which of PC, FCI and RAI to schedule.

Use the prepared Whydra interpreter. Each fit runs in its library's fresh
process. Filters select work from the same immutable output plan on resume.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "runner_impl"))
sys.path.insert(0, str(HERE / "setup"))
from stage_inputs import whydra_run_identity
from portable import benchmark_path, executable, locked, read

PAIRS = {"whydra-cuda": ("PC", "FCI", "RAI"), "andrey-cuda": ("PC", "FCI")}
SEEDS = [0, 1, 2, 3, 4]
PHASES = {"initial": ("results", "metrics", 1800), "retry": ("retries", "retry-metrics", 10800)}


def build_plan(data, manifest, recipe, timeout, ram_bytes):
    from common import file_hash, inside
    import numpy as np

    cases = {}
    tasks = []
    for case in sorted(manifest["cases"], key=lambda c: (c["variables"], c["id"])):
        cid = case["id"]
        if cid in cases or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", cid):
            raise ValueError(f"Invalid or duplicate case ID: {cid}")
        folder = inside(data, case["path"])
        if not {"data.npy", "recipe.json"} <= case["files"].keys():
            raise ValueError(f"Missing observation or recipe hash for {cid}")
        for name, sha in case["files"].items():
            if file_hash(inside(folder, name)) != sha:
                raise ValueError(f"Source checksum mismatch: {cid}/{name}")
        # An unlisted truth file could otherwise silently change the scores.
        for name in ("truth_cpdag.json", "truth_pag.json", "adjacency.npy"):
            if (folder / name).exists() and name not in case["files"]:
                raise ValueError(f"Unhashed truth input: {cid}/{name}")
        observations = np.load(folder / "data.npy", mmap_mode="r", allow_pickle=False)
        if (observations.shape != (case["rows"], case["variables"]) or
                len(case["nodes"]) != case["variables"] or len(set(case["nodes"])) != case["variables"] or
                read(folder / "recipe.json")["nodes"] != case["nodes"]):
            raise ValueError(f"Data dimensions or ordered labels differ from the case manifest: {cid}")
        del observations
        seeds = case.get("repeat_seeds", manifest.get("repeat_seeds", SEEDS))
        if (not isinstance(seeds, list) or not seeds or seeds[0] != 0 or
                any(type(v) is not int or v < 0 or v >= 2**32 for v in seeds) or len(set(seeds)) != len(seeds)):
            raise ValueError(f"Invalid repeat_seeds for {cid}. Begin with zero, then use unique integer fit seeds.")
        algorithms = case.get("algorithms", ["PC", "FCI", "RAI"])
        if not isinstance(algorithms, list) or not algorithms or set(algorithms) - set(PAIRS["whydra-cuda"]):
            raise ValueError(f"Invalid algorithm list for {cid}: {algorithms}")
        cases[cid] = case
        for library, supported in PAIRS.items():
            parameters = recipe["libraries"][library.split("-")[0]]["parameters"]
            for algorithm in supported:
                if algorithm not in algorithms or (case.get("hidden_nodes") and algorithm != "FCI"):
                    continue
                for seed in seeds:
                    tasks.append(dict(id=f"{library}-{algorithm.lower()}-{cid}-r{seed}",
                        library=library, algorithm=algorithm, seed=seed, graph_seed=case["seed"],
                        dataset_id=cid, nodes=case["nodes"], n_jobs=1, reference_workers=1,
                        suite=case["suite"], family=case["family"], capture_native_graph=True,
                        parameters=parameters, limits=dict(cpu_budget=1, timeout_seconds=timeout,
                            sample_seconds=recipe["limits"]["sample_seconds"], memory_bytes=ram_bytes)))
    if not tasks:
        raise ValueError("Empty CUDA sweep")
    return tasks, cases


def group(task):
    return task["library"], task["algorithm"], task["dataset_id"]


def decision(task, phase, completed, previous, prior_timeouts):
    """Return a policy marker only for unexecuted slots."""
    setting = group(task)
    if phase == "retry":
        initial = previous.get(setting, {})
        if not initial or 0 not in initial:
            return {"status": "awaiting_initial"}
        if "timeout" not in initial.values():
            return {"status": "initial_limit_not_reached"}
    first = completed.get((*setting, 0), {})
    if task["seed"] and first.get("status") in {"timeout", "timeout_inferred"}:
        return {"status": "skipped_after_repeat_zero_timeout", "source": first["source"]}
    if phase == "retry":
        for earlier, source in prior_timeouts:
            if (earlier["library"] == task["library"] and earlier["algorithm"] == task["algorithm"] and
                    earlier["family"] == task["family"] and earlier["suite"] == task["suite"] and
                    earlier["graph_seed"] == task["graph_seed"] and
                    len(earlier["nodes"]) <= len(task["nodes"])):
                return {"status": "timeout_inferred", "source": source}
    return None


def device_identity():
    import psutil
    hardware = {"cpu": platform.processor(), "os": platform.platform(),
                "logical_cpus": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total}
    smi = shutil.which("nvidia-smi")
    if smi:
        hardware["gpus"] = subprocess.check_output([smi, "--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits"], text=True, timeout=15).strip().splitlines()
    return hardware


def phase_manifest(run, data, tasks, hardware, whydra=None):
    from common import atomic_json, file_hash
    run.mkdir(parents=True, exist_ok=True)
    source = data / "manifest.json"
    identity = {"hardware": hardware, "source": "mixed CUDA sweep / classical runner 8932128f9155a799584cbf5709a716b81766e0ed",
                "runtime": "native isolated processes", "dataset_manifest_sha256": file_hash(source),
                "isolation": "one logical CPU on Windows/Linux, one thread per BLAS pool, sampled process-tree RSS limit"}
    if whydra is not None:
        identity["whydra"] = whydra
    manifest = {"identity": identity, "tasks": tasks}
    if (run / "manifest.json").exists():
        if read(run / "manifest.json") != manifest or file_hash(run / "dataset-manifest.json") != identity["dataset_manifest_sha256"]:
            raise ValueError(f"Run plan, hardware or dataset hashes changed in {run}. Use a new output directory.")
    else:
        stray = [p for p in run.iterdir() if p.name != "dataset-manifest.json"]
        if stray:
            raise ValueError(f"{run} already has results without a size-sweep manifest")
        saved = run / "dataset-manifest.json"
        if saved.exists() and file_hash(saved) != identity["dataset_manifest_sha256"]:
            raise ValueError(f"Existing dataset receipt differs from {source}: {saved}")
        shutil.copyfile(source, saved)
        atomic_json(run / "manifest.json", manifest)


def selected(task, args):
    return ((not args.libraries or task["library"] in args.libraries) and
            (not args.algorithms or task["algorithm"] in args.algorithms) and
            (not getattr(args, "repeat_seeds", None) or task["seed"] in args.repeat_seeds) and
            (not args.sizes or len(task["nodes"]) in args.sizes))


def study_environment(root):
    env = dict(os.environ, PYTHONUTF8="1", JAVA_HOME=str(root / "java21"),
               CUDA_HOME=str(root / "cuda128"), CUDA_PATH=str(root / "cuda128"))
    env["PATH"] = os.pathsep.join([str(root / "cuda128/bin"), str(root / "java21/bin"), env["PATH"]])
    return env


def check_retry_build(destination, pin):
    initial = destination / PHASES["initial"][0] / "manifest.json"
    if not initial.is_file() or read(initial)["identity"].get("whydra") != pin:
        raise ValueError("Retries require initial records from the same Whydra build.")


def run_phase(args, phase, tasks, cases, root, data, destination, config, hardware):
    import psutil
    from common import atomic_json
    from launch import archive_previous, GPUAccounting, launch_one

    label, metric_dir, _ = PHASES[phase]
    run = destination / label
    pin = whydra_run_identity(root) if any(t["library"].startswith("whydra-") for t in tasks) else None
    if phase == "retry" and pin is not None:
        check_retry_build(destination, pin)
    phase_manifest(run, data, tasks, hardware, pin)
    slots = [t for t in tasks if selected(t, args)]
    if not slots:
        raise ValueError("No matching datasets and algorithms")
    print(f"{phase}: selected {len(slots)} of {len(tasks)} slots", flush=True)
    if not args.score_only:
        previous = {}
        if phase == "retry":
            initial = destination / PHASES["initial"][0] / "settings"
            for path in initial.glob("*/record.json"):
                item = read(path)
                previous.setdefault(group(item["task"]), {})[item["task"]["seed"]] = item["result"]["status"]
        devices = GPUAccounting()
        cpu = psutil.Process().cpu_affinity()[0] if hasattr(psutil.Process, "cpu_affinity") else None
        completed, prior_timeouts = {}, []
        policy_path = run / "policy.json"
        policy = read(policy_path) if policy_path.exists() else {}
        statuses = {}
        for task in tasks:
            path = run / "settings" / task["id"] / "record.json"
            if path.exists():
                record = read(path)
                if record["task"] != task:
                    raise ValueError(f"Archived fit disagrees with plan: {task['id']}")
                statuses[task["id"]] = record["result"]["status"]

        def progress(current=None):
            atomic_json(run / "progress.json", {"phase": phase, "plan_slots": len(tasks), "current": current,
                "finalized_attempts": len(statuses), "attempt_outcomes": dict(Counter(statuses.values())),
                "unmeasured_slots_by_reason": dict(Counter(v["status"] for v in policy.values())),
                "updated_at_unix": time.time()})

        for task in tasks:
            tid = task["id"]
            if tid not in statuses:
                if not selected(task, args):
                    if tid in policy:
                        completed[(*group(task), task["seed"])] = {**policy[tid], "source": policy[tid].get("source", tid)}
                    continue
                skip = decision(task, phase, completed, previous, prior_timeouts)
                if skip:
                    policy[tid] = skip
                    completed[(*group(task), task["seed"])] = {**skip, "source": skip.get("source", tid)}
                    atomic_json(policy_path, policy)
                    progress()
                    continue
                python = executable(root, config, task["library"])
                if not python or not python.is_file():
                    raise FileNotFoundError(f"Configure {task['library']} in {root / 'interpreters.json'}")
                archive_previous(run / "settings" / tid, task)
                progress(tid)
                print(f"START {phase} {tid}", flush=True)
                statuses[tid] = launch_one(root, task, python, cases[task["dataset_id"]], devices, cpu, runs=run, data=data)
                print(f"END {phase} {tid} {statuses[tid]}", flush=True)
            policy.pop(tid, None)
            completed[(*group(task), task["seed"])] = {"status": statuses[tid], "source": tid}
            if statuses[tid] == "timeout":
                prior_timeouts.append((task, tid))
            progress()
        atomic_json(policy_path, policy)
        progress()
    if not args.no_score:
        python = executable(root, config, "metrics")
        if not python or not python.is_file():
            raise FileNotFoundError("Configure the metrics interpreter in interpreters.json")
        subprocess.run([python, "-B", HERE / "runner_impl/score.py", "--root", root,
                        "--runs", run, "--data", data, "--output", destination / metric_dir],
                       env=study_environment(root), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--data", type=Path, required=True, help="Verified classical case collection")
    parser.add_argument("--output", type=Path, required=True, help="Dedicated size-study directory")
    parser.add_argument("--phase", choices=["all", "initial", "retry"], default="all")
    parser.add_argument("--timing-mode", choices=["cold", "warm"], help="Use the matched, synchronized host-matrix fit clock")
    parser.add_argument("--libraries", choices=list(PAIRS), nargs="+")
    parser.add_argument("--algorithms", choices=["PC", "FCI", "RAI"], nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--repeat-seeds", type=int, nargs="+")
    parser.add_argument("--manifest-sha256", help="Require a specific data manifest hash")
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs and print the plan without launching or writing")
    score = parser.add_mutually_exclusive_group()
    score.add_argument("--no-score", action="store_true", help="Run fits and defer scoring")
    score.add_argument("--score-only", action="store_true", help="Score existing records")
    args = parser.parse_args()
    root, data, out = (p.resolve() for p in (args.root, args.data, args.output))
    benchmark_path(root)
    from common import file_hash
    if out == root or out.is_relative_to(root / "results") or out.is_relative_to(root / "metrics") or out.is_relative_to(data):
        parser.error("--output must be separate from the original study and input data")
    source = data / "manifest.json"
    sha = file_hash(source)
    if args.manifest_sha256 and args.manifest_sha256.lower() != sha:
        raise ValueError("Data manifest SHA-256 mismatch")
    manifest = read(source)
    recipe = read(root / "classical/benchmarking/synthetic/configs/comparison.json")
    hardware = device_identity()
    ram = int(recipe["limits"]["memory_fraction"] * hardware["ram_bytes"])
    tasks, cases = build_plan(data, manifest, recipe, PHASES["initial"][2], ram)
    if args.timing_mode:
        warm_case, = [c for c in cases.values() if c["variables"] == 10 and c["rows"] == 10000 and c["seed"] == 0]
        for task in tasks:
            task.update(timing_mode=args.timing_mode, warmup_dataset_id=warm_case["id"],
                        warmup_nodes=warm_case["nodes"], warmup_case_path=warm_case["path"],
                        warmup_data_sha256=warm_case["files"]["data.npy"])
    slots = [t for t in tasks if selected(t, args)]
    if not slots:
        parser.error("No matching configurations")
    print(json.dumps({"manifest_sha256": sha, "planned_slots_per_phase": len(tasks), "selected_slots": len(slots),
                     "by_size": dict(Counter(len(t["nodes"]) for t in slots)), "memory_budget_bytes": ram}))
    if args.dry_run:
        return
    config = read(root / "interpreters.json")
    phases = list(PHASES) if args.phase == "all" else [args.phase]
    # Apply the same private toolkit/JRE search paths to spawned fit workers as run_study.py.
    os.environ.update(study_environment(root))
    with locked(out / "queue.lock"), locked(root / "results/launcher.lock"):
        for phase in phases:
            timed_tasks = [{**t, "limits": {**t["limits"], "timeout_seconds": PHASES[phase][2]}} for t in tasks]
            run_phase(args, phase, timed_tasks, cases, root, data, out, config, hardware)


if __name__ == "__main__":
    main()
