"""Launch the single-worker classical comparison on the frozen five-graph study."""
import argparse
from contextlib import closing
from collections import Counter
import csv
import gzip
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

import psutil

from portable import DEFAULT_ROOT, HERE, MANIFEST_SHA, benchmark_path, executable, fit_environment, locked, read

# Put the historically slow pcalg/FCI queue after every other candidate and seed.
MATCHES = {"whydra-cuda": ("PC", "FCI", "RAI"), "causal-learn": ("PC", "FCI"),
           "whydra-cpu": ("PC", "FCI", "RAI"), "tetrad": ("PC", "FCI"), "andrey": ("PC",),
           "gcastle": ("PC",), "pgmpy": ("PC",), "bnlearn-r": ("PC",), "pcalg": ("PC", "FCI")}


class GPUAccounting:
    """Track only per-process NVML values. WDDM may withhold these values."""
    def __init__(self):
        self.nvml = None
        self.handles = []
        self.reason = "Process GPU memory was unavailable."
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i)
                            for i in range(pynvml.nvmlDeviceGetCount())]
        except Exception as error:
            self.reason = str(error)

    def usage(self, pids):
        if self.nvml is None:
            return None
        values = []
        try:
            for handle in self.handles:
                for proc in self.nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                    if proc.pid in pids:
                        if proc.usedGpuMemory is None or proc.usedGpuMemory >= 2**63:
                            self.reason = "The NVIDIA driver withheld per-process memory (common in Windows WDDM)."
                            return None
                        values.append(proc.usedGpuMemory)
        except Exception as error:
            self.reason = str(error)
            return None
        return sum(values) / 2**20 if values else None


def plan(root):
    from common import file_hash, inside
    dataset = root / "datasets"
    if file_hash(dataset / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Frozen layered dataset manifest checksum mismatch.")
    recipe = read(root / "classical/benchmarking/synthetic/cluster_layered/recipes/single.json")
    limits = {"cpu_budget": 1, "memory_bytes": recipe["limits"]["memory_bytes"],
              "sample_seconds": recipe["limits"]["sample_seconds"], "timeout_seconds": 1800}
    tasks = []
    for case in read(dataset / "manifest.json")["cases"]:
        folder = inside(dataset, case["path"])
        for name, sha in case["files"].items():
            if file_hash(inside(folder, name)) != sha:
                raise ValueError(f"Frozen file checksum mismatch: {case['id']}/{name}")
        for label, algorithms in MATCHES.items():
            source = "whydra" if label.startswith("whydra-") else label
            for algorithm in algorithms:
                if algorithm not in recipe["libraries"][source]["algorithms"]:
                    raise ValueError(f"Pair absent from classical single recipe: {source}/{algorithm}")
                tasks.append(dict(id=f"{label}-{algorithm.lower()}-s{case['seed']}", library=label,
                                  algorithm=algorithm, seed=recipe["repeat_seeds"][0], graph_seed=case["seed"],
                                  dataset_id=case["id"], nodes=case["nodes"], n_jobs=1, reference_workers=1,
                                  suite=case["suite"], family=case["family"], capture_native_graph=True,
                                  parameters=recipe["libraries"][source]["parameters"], limits=limits))
    return sorted(tasks, key=lambda t: (t["library"] == "pcalg" and t["algorithm"] == "FCI",
                                        t["graph_seed"]))


def descendants(parent):
    try:
        return [parent] + parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def terminate(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=30)


def snapshot(parent, writer, accelerator, accounting, gate=None):
    """Write simultaneous tree samples in the format consumed by resource_metrics."""
    now = time.time()
    rss = 0
    pids = []
    for proc in descendants(parent):
        created, user, system = accounting.observe(proc)
        memory = None
        try:
            if os.name != "nt":
                try:
                    memory = proc.memory_full_info()
                except psutil.AccessDenied:
                    pass
            if memory is None:
                memory = proc.memory_info()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            if created is None:
                continue
        pids.append(proc.pid)
        measured_rss = getattr(memory, "rss", None)
        if measured_rss is not None:
            rss += measured_rss
        writer.writerow((now, proc.pid, getattr(memory, "pss", None), measured_rss, created, user, system))
    if accelerator is None:
        return rss, None
    value = gate.gpu_memory(lambda: accelerator.usage(pids)) if gate else accelerator.usage(pids)
    return rss, value


def supervise(command, folder, env, task, accelerator, cpu, gate=None):
    """End the isolated process tree at the requested time or sampled RSS cap."""
    from common import atomic_json
    from cpu_accounting import TreeCPU
    started = time.monotonic()
    peak = None
    samples = 0
    limits = task["limits"]
    process_wall = None
    cpu_used = None
    exit_status = None
    interval = min(0.5, limits["sample_seconds"])
    with closing(TreeCPU()) as accounting, (folder / "worker.log").open("w", encoding="utf-8") as log, gzip.open(
            folder / "processes.csv.gz", "wt", newline="") as trace:
        writer = csv.writer(trace)
        writer.writerow(("unix_time", "pid", "pss_bytes", "rss_bytes", "created_at", "user_cpu_seconds", "system_cpu_seconds"))
        proc = subprocess.Popen(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=os.name != "nt")
        try:
            parent = psutil.Process(proc.pid)
            atomic_json(folder / "process.json", {"pid": proc.pid, "create_time": parent.create_time()})
            if cpu is not None:
                parent.cpu_affinity([cpu])
                cpu_used = parent.cpu_affinity()
            while proc.poll() is None:
                cycle_start = time.monotonic()
                rss, mib = snapshot(parent, writer, accelerator, accounting, gate)
                samples += 1
                if gate and gate.running([p.pid for p in descendants(parent)]):
                    exit_status = {"status": "excluded_gpu_activity", "error": gate.reason}
                    break
                if mib is not None:
                    peak = mib if peak is None else max(peak, mib)
                if rss > limits["memory_bytes"]:
                    exit_status = {"status": "memory_limit", "error": "Sampled tree RSS exceeded the single-fit budget."}
                    break
                remaining = limits["timeout_seconds"] - (time.monotonic() - started)
                if remaining <= 0:
                    exit_status = {"status": "timeout", "error": f"Per-fit {limits['timeout_seconds']:,}-second deadline reached."}
                    break
                try:
                    proc.wait(timeout=max(0.0, min(remaining, interval - (time.monotonic() - cycle_start))))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            terminate(proc)
        process_wall = time.monotonic() - started
        resources = accounting.finish(proc, process_wall)
    if exit_status:
        result = exit_status
    elif proc.returncode == 0 and (folder / "result.json").is_file():
        result = read(folder / "result.json")
    else:
        result = {"status": "failed", "error": f"Worker exited with code {proc.returncode}; see worker.log."}
    result["returncode"] = proc.returncode
    result["wall_seconds"] = process_wall
    result["cpu_set"] = cpu_used
    result["resources"] = {**resources, "samples": samples, "sample_interval_seconds": interval}
    if os.name == "nt":
        result["resources"]["pss_availability"] = {"status": "missing_input",
            "reason": "Windows process snapshots supply RSS without proportional set size (PSS)."}
    if accelerator:
        result["resources"]["peak_accelerator_mib"] = {
            "value": peak, "status": "ok" if peak is not None else "missing_input",
            "source": "NVML per-process compute-memory snapshots at 0.5s, summed over the fit process tree",
            "reason": None if peak is not None else accelerator.reason}
    return result


def launch_one(root, task, exepath, case, accelerator, cpu, *, runs=None, data=None):
    dest = (runs or root / "results") / "settings" / task["id"]
    def perform(folder, gate=None):
        return launch_record(root, task, exepath, case, accelerator, cpu, data, folder, gate)
    if "timing_mode" in task and os.environ.get("WHYDRA_GPU_GATE_ROOT"):
        from gpu_isolation import guarded
        key = "/".join([task["timing_mode"], runs.name, task["id"]])
        return guarded(Path(os.environ["WHYDRA_GPU_GATE_ROOT"]), key, dest, perform)
    return perform(dest)


def launch_record(root, task, exepath, case, accelerator, cpu, data, folder, gate):
    from common import atomic_json, file_hash, inside
    from graphs import canonical_graph, graph_hash
    folder.mkdir(parents=True, exist_ok=True)
    source = inside(data or root / "datasets", case["path"])
    request = dict(task, data_path=str(source / "data.npy"), data_csv_path=str(source / "data.csv"),
                   csv_header=True)
    if task.get("timing_mode") == "warm":
        request["warmup_path"] = str(inside(data, task["warmup_case_path"]) / "data.npy")
    atomic_json(folder / "request.json", request)
    if task["library"] in {"pcalg", "bnlearn-r"}:
        command = [str(exepath), "--vanilla", str(root / "classical/benchmarking/synthetic/adapters/r_worker.R")]
    else:
        command = [str(exepath), "-B", str(HERE / "fit.py"), str(root)]
    command.extend([str(folder / "request.json"), str(folder / "result.json")])
    env = fit_environment(root, task["library"], cpu)
    started = time.monotonic()
    try:
        result = supervise(command, folder, env, task, accelerator, cpu, gate)
    except Exception as error:
        result = {"status": "failed", "error": f"Worker supervision: {type(error).__name__}: {error}"}
    result["total_seconds"] = time.monotonic() - started
    if result["status"] == "ok":
        try:
            graph = canonical_graph(result["graph"])
            if set(graph["nodes"]) != set(case["nodes"]):
                raise ValueError("Labels differ from the frozen case.")
            if not (math.isfinite(result["fit_seconds"]) and 0 < result["fit_seconds"] <= result["total_seconds"]):
                raise ValueError("Fit time must be positive and inside the end-to-end interval.")
            result.update(graph=graph, graph_hash=graph_hash(graph))
        except (ValueError, KeyError, TypeError) as error:
            result.update(status="invalid_graph", error=str(error))
    receipts = {p.name: file_hash(p) for p in (HERE / "fit.py", HERE / "launch.py", HERE / "portable.py")}
    if task["library"] == "whydra-cuda":
        receipts["cuda_fit.py"] = file_hash(HERE / "cuda_fit.py")
    elif task["library"] == "andrey-cuda":
        receipts["andrey_cuda.py"] = file_hash(HERE / "andrey_cuda.py")
    receipts["cpu_accounting.py"] = file_hash(HERE / "cpu_accounting.py")
    if "timing_mode" in task:
        receipts["matched_fit.py"] = file_hash(HERE / "matched_fit.py")
        if gate is not None:
            receipts["gpu_isolation.py"] = file_hash(HERE / "gpu_isolation.py")
    prefix = root / "whydra"
    if task["library"].startswith("whydra-") and (prefix / ".git").exists() and shutil.which("git"):
        revision = subprocess.run(["git", "-C", str(prefix), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, timeout=10)
        if revision.returncode == 0:
            receipts["whydra_commit"] = revision.stdout.strip()
    atomic_json(folder / "record.json", {"task": task, "result": result, "executable": str(exepath),
                                         "launch_provenance": receipts})
    return result["status"]


def archive_previous(folder, task):
    """Retain partial and failed attempts before replay. Never displace a live fit."""
    from common import atomic_json
    files = [p for p in folder.iterdir() if p.name != "attempts"] if folder.is_dir() else []
    if not files:
        return
    pidfile = folder / "process.json"
    if pidfile.is_file():
        pid = read(pidfile)
        try:
            process = psutil.Process(pid["pid"])
            if abs(process.create_time() - pid["create_time"]) < 0.01 and process.is_running():
                raise RuntimeError(f"An earlier worker for {task['id']} still exists: PID {process.pid}")
        except psutil.NoSuchProcess:
            pass
    archive = folder / "attempts" / str(time.time_ns())
    archive.mkdir(parents=True)
    for path in files:
        path.rename(archive / path.name)
    if not (archive / "record.json").exists():
        atomic_json(archive / "record.json", {"task": task, "result": {"status": "interrupted",
                    "error": "Earlier attempt did not finalize."}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--only", nargs="+", choices=list(MATCHES))
    parser.add_argument("--algorithms", nargs="+", choices=["PC", "FCI", "RAI"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(5))
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    benchmark_path(root)
    from common import atomic_json, file_hash
    run = root / "results"
    with locked(run / "launcher.lock"):
        tasks = plan(root)
        sys.path.insert(0, str(HERE.parent / "setup"))
        from stage_inputs import whydra_run_identity
        inputs = root / "datasets/manifest.json"
        cases = {case["id"]: case for case in read(inputs)["cases"]}
        hardware = {"cpu": platform.processor(), "os": platform.platform(),
                    "logical_cpus": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total}
        smi = shutil.which("nvidia-smi")
        if smi:
            found = subprocess.run([smi, "--query-gpu=name,uuid,driver_version,memory.total",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
            hardware["gpus"] = found.stdout.strip().splitlines()
        identity = {"whydra": whydra_run_identity(root), "dataset_manifest_sha256": MANIFEST_SHA, "source": "classical 8932128f9155a799584cbf5709a716b81766e0ed",
                    "runtime": "native isolated processes", "hardware": hardware,
                    "isolation": "one logical CPU if supported, threadpools=1, 0.5s process sampling, 12 GiB sampled RSS cap"}
        if not (run / "manifest.json").exists():
            shutil.copyfile(inputs, run / "dataset-manifest.json")
            identity["launcher_files"] = {p.name: file_hash(p) for p in HERE.glob("*.py")}
            atomic_json(run / "manifest.json", {"identity": identity, "tasks": tasks})
        elif (read(run / "manifest.json")["tasks"] != tasks or
              file_hash(run / "dataset-manifest.json") != MANIFEST_SHA or
              read(run / "manifest.json")["identity"].get("whydra") != identity["whydra"] or
              read(run / "manifest.json")["identity"]["hardware"] != hardware):
            raise RuntimeError("Run identity, frozen data, plan or hardware changed; use a fresh results directory.")
        cpu = psutil.Process().cpu_affinity()[0] if hasattr(psutil.Process, "cpu_affinity") else None
        devices = GPUAccounting()
        statuses = {}
        for task in tasks:
            path = run / "settings" / task["id"] / "record.json"
            if path.exists():
                statuses[task["id"]] = read(path)["result"]["status"]

        def progress(state, current=None, unavailable=None):
            atomic_json(run / "progress.json", {"state": state, "total": len(tasks), "completed": len(statuses),
                        "counts": dict(Counter(statuses.values())), "current": current,
                        "unconfigured": sorted(unavailable or []), "updated_at_unix": time.time()})
        unavailable = set()
        for task in tasks:
            if (args.only and task["library"] not in args.only) or (args.seeds and task["graph_seed"] not in args.seeds):
                continue
            if args.algorithms and task["algorithm"] not in args.algorithms:
                continue
            status = statuses.get(task["id"])
            if status and (not args.retry_failed or status == "ok"):
                continue
            exe = executable(root, read(root / "interpreters.json"), task["library"])
            if exe is None or not exe.is_file():
                unavailable.add(task["library"])
                continue
            archive_previous(run / "settings" / task["id"], task)
            progress("running", task["id"], unavailable)
            print(f"START {task['id']} {exe}", flush=True)
            statuses[task["id"]] = launch_one(root, task, exe, cases[task["dataset_id"]],
                                               devices if task["library"] == "whydra-cuda" else None, cpu)
            print(f"END {task['id']} {statuses[task['id']]}", flush=True)
            progress("running", unavailable=unavailable)
        progress("completed" if len(statuses) == len(tasks) else "partial", unavailable=unavailable)
        print(read(run / "progress.json"), flush=True)


if __name__ == "__main__":
    main()
