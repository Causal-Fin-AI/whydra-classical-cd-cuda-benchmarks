"""Admit CUDA measurements only after observing an idle device and checking external GPU work."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import psutil

IDLE_LIMIT = 15
IDLE_SAMPLES = 10               # One sample per second, before the worker exists.
POST_SAMPLES = 3
EXTERNAL_LIMIT = 25
EXTERNAL_SPIKE = 70
UNATTRIBUTED_LIMIT = 60
MAX_HEARTBEAT_SECONDS = 6.0
DRIVER_TIMEOUT_SECONDS = 2.0
DETECTOR_VERSION = 2


class BoundedProbe:
    """Keep the caller's deadline live even if the driver blocks its native thread."""
    def __init__(self):
        self.thread = None

    def call(self, operation):
        if self.thread is not None and self.thread.is_alive():
            raise TimeoutError("A previous telemetry request is still in the driver")
        result = []
        def capture():
            try:
                result.append((True, operation()))
            except Exception as error:
                result.append((False, error))
        self.thread = threading.Thread(target=capture, daemon=True)
        self.thread.start()
        self.thread.join(timeout=DRIVER_TIMEOUT_SECONDS)
        if self.thread.is_alive():
            raise TimeoutError("NVIDIA driver sample exceeded its acquisition deadline")
        valid, value = result[0]
        if not valid:
            raise value
        return value


def continuity_error(current, previous):
    """Both clocks must progress and cover the preceding interval."""
    if previous is None:
        return None
    wall = current[0]-previous[0]
    steady = current[1]-previous[1]
    if max(wall, steady) > MAX_HEARTBEAT_SECONDS or min(wall, steady) < 0:
        return "Unobserved interval or clock reversal in GPU telemetry"
    if abs(wall-steady) > 1:
        return "UTC and monotonic GPU telemetry clocks disagree"
    return None


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def new_readings(samples, previous, now_us):
    """Deduplicate driver timestamps and discard observations older than 2.5 seconds."""
    newest = previous
    by_pid = {}
    for item in samples:
        stamp = item.timeStamp
        if stamp <= previous or stamp < now_us - 2_500_000 or stamp > now_us + 1_000_000:
            continue
        newest = max(newest, stamp)
        if item.smUtil <= 100:
            by_pid[item.pid] = max(by_pid.get(item.pid, 0), item.smUtil)
    return newest, by_pid


class Board:
    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() != 1:
            raise RuntimeError("The matched study requires one visible physical GPU")
        self.nv = pynvml
        self.device = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.last = int(time.time() * 1e6) - 1_000_000

    def sample(self, owned):
        nv, h = self.nv, self.device
        now = time.time()
        util = nv.nvmlDeviceGetUtilizationRates(h)
        try:
            rows = nv.nvmlDeviceGetProcessUtilization(h, self.last)
        except nv.NVMLError_NotFound:
            rows = []  # No process samples newer than the cursor.
        self.last, loads = new_readings(rows, self.last, int(now * 1e6))
        return dict(utc=now, board_sm=int(util.gpu), memory_mib=round(nv.nvmlDeviceGetMemoryInfo(h).used / 2**20, 1),
                    power_w=round(nv.nvmlDeviceGetPowerUsage(h)/1000, 1),
                    owned_sm=min(100, sum(v for pid,v in loads.items() if pid in owned)),
                    external_sm=min(100, sum(v for pid,v in loads.items() if pid not in owned)),
                    fresh_pid_samples=len(loads), latest_driver_timestamp_us=self.last)


class Gate:
    def __init__(self, path, key, trial):
        self.log, self.key, self.trial = path, key, trial
        self.board = None
        self.board_probe = BoundedProbe()
        self.memory_probe = BoundedProbe()
        self.previous_clocks = None
        self.owned = set()
        self.reason = None
        self.last_sample = 0.0
        self.external_streak = self.unknown_streak = self.missing_streak = 0
        self.counts = Counter()

    def sample(self, phase):
        started = (time.time(), time.monotonic())
        owned = frozenset(self.owned)
        def poll():
            if self.board is None:
                self.board = Board()
            return self.board.sample(owned)
        try:
            row = self.board_probe.call(poll)
        except Exception as error:
            row = {"utc":time.time(), "error":type(error).__name__ + ": " + str(error)}
        stopped = (time.time(), time.monotonic())
        gap = continuity_error(started, self.previous_clocks) or continuity_error(stopped,started)
        if gap:
            row["error"] = gap
            if phase != "pre":
                self.reason = self.reason or gap
        if max(stopped[0]-started[0], stopped[1]-started[1]) > DRIVER_TIMEOUT_SECONDS + 0.25:
            row["error"] = "Sampling thread returned after the acquisition deadline"
            if phase != "pre":
                self.reason = self.reason or row["error"]
        row.update(sample_started_utc=started[0], sample_started_monotonic=started[1],
                   sample_ended_utc=stopped[0], sample_ended_monotonic=stopped[1])
        self.previous_clocks = started
        self.counts[phase] += 1
        append(self.log, {**row, "phase":phase})
        self.last_sample = time.monotonic()
        return row

    def gpu_memory(self, fn):
        try:
            return self.memory_probe.call(fn)
        except Exception:
            return None  # The separate, mandatory SM monitor governs timing admission.

    def wait(self):
        consecutive = 0
        while consecutive < IDLE_SAMPLES:
            r = self.sample("pre")
            if "error" not in r and r["board_sm"] <= IDLE_LIMIT and r["external_sm"] <= IDLE_LIMIT:
                consecutive += 1
            else:
                consecutive = 0
            if consecutive < IDLE_SAMPLES:
                time.sleep(1)

    def running(self, pids):
        self.owned.update(pids)  # Keep exited children until GPU driver samples have settled.
        if time.monotonic() - self.last_sample < 1:
            return False
        r = self.sample("worker")
        if "error" in r:
            self.missing_streak += 1
            if self.missing_streak >= 2:
                self.reason = "Worker device telemetry unavailable"
            return bool(self.reason)
        self.missing_streak = 0
        self.external_streak = self.external_streak + 1 if r["external_sm"] >= EXTERNAL_LIMIT else 0
        # A long high board interval with no attributable work is unusable rather
        # than proof of a competing process. Short driver sampling lags are routine.
        unknown = r["board_sm"] >= UNATTRIBUTED_LIMIT and r["owned_sm"] < 15 and r["external_sm"] < EXTERNAL_LIMIT
        self.unknown_streak = self.unknown_streak + 1 if unknown else 0
        if r["external_sm"] >= EXTERNAL_SPIKE or self.external_streak >= 3:
            self.reason = "External process GPU SM activity during the worker"
        elif self.unknown_streak >= 6:
            self.reason = "Sustained high board activity without process attribution"
        return bool(self.reason)

    def after(self):
        # The GPU driver reports SM activity after its sample period. Retain the
        # worker PID set here to distinguish its own last synchronization.
        time.sleep(1.3)
        for i in range(POST_SAMPLES):
            r = self.sample("post")
            if "error" in r:
                self.reason = self.reason or "Post-worker device telemetry unavailable"
            elif r["external_sm"] >= EXTERNAL_LIMIT or r["board_sm"] > IDLE_LIMIT:
                self.reason = self.reason or "Post-worker device was not idle"
            if i+1 < POST_SAMPLES:
                time.sleep(1)


def guarded(evidence, key, destination, operation):
    """Stage outputs privately, quarantine contamination, and retry after an idle window."""
    for folder in (evidence / "pending" / key).glob("*"):
        pidfile = folder / "process.json"
        if pidfile.exists():
            saved = json.loads(pidfile.read_text(encoding="utf-8"))
            try:
                running = psutil.Process(saved["pid"])
                if abs(running.create_time()-saved["create_time"]) < 0.01:
                    raise RuntimeError(f"An earlier worker for {key} is still running")
            except psutil.NoSuchProcess:
                pass
        excluded = evidence / "excluded" / key / folder.name
        excluded.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(excluded)
        append(evidence/"ledger.jsonl", dict(state="excluded", utc=time.time(), key=key, trial=folder.name,
               reason="Coordinator interrupted before publishing isolated measurement",
               evidence=excluded.relative_to(evidence).as_posix()))
    while True:
        trial = str(time.time_ns())
        relative = Path(key) / trial
        directory = evidence / "pending" / relative
        directory.mkdir(parents=True)
        check_log = evidence / "checks" / relative / "samples.jsonl"
        gate = Gate(check_log, key, trial)
        ledger = evidence / "ledger.jsonl"
        def entry(state, **fields):
            append(ledger, dict(state=state, key=key, trial=trial, utc=time.time(), detector_version=DETECTOR_VERSION,
                   guard_sha256=source_sha,
                   samples=str(check_log.relative_to(evidence).as_posix()), **fields))
        source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        entry("waiting_for_idle")
        gate.wait()
        entry("admitted_to_run")
        result = operation(directory, gate)
        gate.after()
        if gate.reason:
            excluded = evidence / "excluded" / relative
            excluded.parent.mkdir(parents=True, exist_ok=True)
            directory.rename(excluded)
            entry("excluded", reason=gate.reason, counts=dict(gate.counts),
                  evidence=str(excluded.relative_to(evidence).as_posix()))
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Publish only after postflight. On resumed studies the existing
        # directory can contain a previous attempts/ archive.
        evidence_record = dict(key=key, trial=trial, sample_counts=dict(gate.counts),
                               detector_version=DETECTOR_VERSION, guard_sha256=source_sha,
                               trace=str(check_log.relative_to(evidence).as_posix()))
        (directory/"gpu-isolation.json").write_text(json.dumps(evidence_record), encoding="utf-8")
        if destination.exists():
            files = sorted(directory.iterdir(), key=lambda p:p.name in {"record.json","comparison.json"})
            for item in files:
                if (destination/item.name).exists():
                    raise FileExistsError(destination/item.name)
                item.rename(destination/item.name)
            directory.rmdir()
        else:
            directory.rename(destination)
        entry("accepted_measurement", counts=dict(gate.counts))
        return result


def watch(command, cwd, env, gate):
    """Supervise a paired skeleton subprocess and all of its own workers."""
    proc = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=os.name != "nt")
    parent = psutil.Process(proc.pid)
    output = Path(command[command.index("--output") + 1])
    (output / "process.json").write_text(json.dumps({"pid":parent.pid, "create_time":parent.create_time()}))
    known = {parent.pid}
    while proc.poll() is None:
        try:
            known.update(p.pid for p in parent.children(recursive=True))
        except psutil.NoSuchProcess:
            pass
        if gate.running(known):
            from launch import terminate
            terminate(proc)
            return
        try:
            proc.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            pass
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
