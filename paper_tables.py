"""Render paper-style tables from a CUDA size sweep, including incomplete studies."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

PHASES = {"initial": ("results", "metrics"), "retry": ("retries", "retry-metrics")}
NAMES = {"whydra-cuda": "Whydra CUDA", "andrey-cuda": "Andrey CUDA correlation + CPU search"}
ACCEPTED = {"ok", "pass", "passed"}
TIMEOUT = {"timeout", "timeout_inferred"}
UNSTARTED = {"not_run", "input_changed", "skipped_memory"}
SKIPPED = "skipped_after_repeat_zero_timeout"
POLICY = {"timeout_inferred", SKIPPED, "awaiting_initial", "initial_limit_not_reached"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def typical(values):
    values = [v for v in values if finite(v)]
    return median(values) if values else None


def number(value):
    return f"{value:.4g}" if finite(value) else "—"


def md_table(headers, rows):
    return ["| " + " | ".join(str(cell) for cell in row) + " |"
            for row in [headers, ["---"] * len(headers), *rows]]


@dataclass
class Slot:
    status: str
    accepted: bool = False
    fit: float | None = None
    audit: str = "unknown"
    resources: dict | None = None
    quality: dict | None = None

    @property
    def measured(self):
        return self.status not in UNSTARTED | POLICY | {"unfinalized"}


def observation(result, metric):
    status = result["status"]
    graph_hash = result.get("graph_hash")
    accepted = bool(graph_hash) and status in ACCEPTED
    if metric and (metric["raw_status"] != status or metric.get("graph_hash") != graph_hash):
        metric = None  # The JSON file can predate a newly completed fit.
    if metric and "fit_seconds" in result:
        scored_fit = metric.get("resources", {}).get("fit_seconds", {})
        if scored_fit.get("status") == "ok" and scored_fit.get("value") != result["fit_seconds"]:
            metric = None  # A repeated fit can return the same graph with a different time.
    metric = metric or {}
    outcome = metric.get("outcome", {})
    audit = {"passed": "pass", "rejected_posthoc": "reject"}.get(outcome.get("outcome"), "unknown")
    resources = metric.get("resources", {})
    fit = result.get("fit_seconds")
    if "fit_seconds" in resources:
        fit = resources["fit_seconds"].get("value")
    wall = result.get("total_seconds")
    if not finite(fit) or (finite(wall) and fit > wall):
        fit = None
    return Slot(status, accepted, fit, audit, resources, metric.get("quality", {}))


def read_phase(study, phase):
    run_dir, metric_dir = PHASES[phase]
    run = study / run_dir
    manifest_path = run / "manifest.json"
    if not manifest_path.exists():
        return {}, {}, {}
    manifest = load(manifest_path)
    tasks = {task["id"]: task for task in manifest["tasks"]}
    if len(tasks) != len(manifest["tasks"]):
        raise ValueError(f"Duplicate task IDs in {manifest_path}")
    policy = load(run / "policy.json") if (run / "policy.json").exists() else {}
    if policy.keys() - tasks.keys() or any(v.get("status") not in POLICY for v in policy.values()):
        raise ValueError(f"Unrecognized task or policy in {run / 'policy.json'}")
    metrics = {}
    source = study / metric_dir / "metrics.json"
    if source.exists():
        report = load(source)
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        matching = [r for r in report["provenance"]["runs"] if r["manifest_sha256"] == manifest_sha]
        if len(matching) != 1:
            raise ValueError(f"Scoring manifest does not match {manifest_path}")
        for row in report["attempts"]:
            if not row["current"] or row["run"] != matching[0]["run"]:
                continue
            tid = row["id"]
            if tid not in tasks or tid in metrics or row["task"] != tasks[tid]:
                raise ValueError(f"Unexpected, duplicate or mismatched scored task {tid} in {source}")
            metrics[tid] = row
    slots = {}
    for tid, task in tasks.items():
        path = run / "settings" / tid / "record.json"
        metric = metrics.get(tid)
        if path.exists():
            record = load(path)
            if task != record["task"]:
                raise ValueError(f"Fit receipt does not match manifest: {path}")
            slots[tid] = observation(record["result"], metric)
        elif metric and metric.get("incomplete_record_evidence"):
            # The collector can see a request file while the worker is still running.
            slots[tid] = Slot("unfinalized")
        elif metric and metric["raw_status"] not in UNSTARTED:
            # Compact exports can omit the raw fit receipts and preserve the scored attempts.
            slots[tid] = observation({"status": metric["raw_status"], "graph_hash": metric["graph_hash"]}, metric)
        else:
            slots[tid] = Slot(policy.get(tid, {}).get("status", "not_run"))
    return tasks, slots, manifest["identity"]


def choose_slots(tids, initial, retry):
    """Retain one effective outcome per planned fit seed, plus outstanding work."""
    selected, pending = [], 0
    retry_eligible = any(initial.get(t, Slot("not_run")).status == "timeout" for t in tids)
    for tid in tids:
        first = initial.get(tid, Slot("not_run"))
        second = retry.get(tid, Slot("not_run"))
        if second.measured or second.status == "timeout_inferred":
            selected.append(second)
        elif second.status == SKIPPED:
            selected.append(first if first.measured else second)
        else:
            selected.append(first)
            if retry_eligible or (first.status != SKIPPED and not first.measured):
                pending += 1
    return selected, pending


def table_cell(rows, workers, pending):
    accepted = [r for r in rows if r.accepted]
    fit = typical(r.fit for r in accepted)
    if fit is not None:
        text = f"{number(fit)} ({workers})"
    elif accepted:
        text = "time unavailable"
    else:
        tried = [r for r in rows if r.measured or r.status in TIMEOUT]
        text = ("TMO" if all(r.status in TIMEOUT for r in tried) else "×") if tried else "—"
    if any(r.audit == "reject" for r in accepted):
        text += "†"
    if any(r.audit == "unknown" for r in accepted):
        text += "?"
    if pending and text != "—":
        text += "‡"
    return text, fit


def metric_value(slot, key, *, resource=False):
    if resource:
        field = (slot.resources or {}).get(key, {})
    else:
        field = (slot.quality or {}).get("metrics", {}).get(key, {})
    return field.get("value") if field.get("status") == "ok" else None


def coverage(slots):
    counts = Counter(("accepted" if r.accepted else r.status) for r in slots if r.measured or r.status in TIMEOUT or r.status == SKIPPED)
    return ", ".join(f"{n} {name}" for name, n in sorted(counts.items())) or "—"


def render(study, skeleton=None):
    itasks, initial, identity = read_phase(study, "initial")
    rtasks, retry, retry_identity = read_phase(study, "retry")
    tasks = itasks or rtasks
    if not tasks:
        raise ValueError("No size-sweep manifest found under results/ or retries/")
    if itasks and rtasks:
        if identity != retry_identity or itasks.keys() != rtasks.keys():
            raise ValueError("Initial and retry study identities or fit IDs differ")
        for tid, task in itasks.items():
            first, second = dict(task), dict(rtasks[tid])
            for item in (first, second):
                item["limits"] = {k: v for k, v in item["limits"].items() if k != "timeout_seconds"}
            if first != second:
                raise ValueError(f"Initial and retry task settings differ: {tid}")
    configs = defaultdict(list)
    by_case = {}
    for tid, t in tasks.items():
        cid = t["dataset_id"]
        by_case[cid] = len(t["nodes"])
        configs[t["algorithm"], t["library"], cid, t["n_jobs"]].append(tid)
    cases = sorted(by_case, key=lambda case: (by_case[case], case))
    widths = Counter(by_case.values())
    case_headers = [str(by_case[c]) if widths[by_case[c]] == 1 else f"{by_case[c]} ({c})" for c in cases]
    rows = sorted({(a, lib) for a, lib, _, _ in configs}, key=lambda v: ({"PC": 0, "FCI": 1, "RAI": 2}.get(v[0], 3), v))
    selected = {}
    cover_rows, quality_rows, memory_rows = [], [], []
    for (algo, lib, cid, workers), tids in sorted(configs.items(), key=lambda item: (
            rows.index(item[0][:2]), cases.index(item[0][2]), item[0][3])):
        effective, pending = choose_slots(tids, initial, retry)
        if len({tasks[t]["seed"] for t in tids}) != len(tids):
            raise ValueError(f"Duplicate fit seed for {algo}, {lib}, {cid}, {workers} workers")
        text, fit = table_cell(effective, workers, pending)
        cell = algo, lib, cid
        # Select the lowest median. Break ties by the smaller worker count.
        rank = (fit is None, fit if fit is not None else math.inf, workers)
        selected.setdefault(cell, []).append((rank, text, fit, effective, pending))
        accepted = [r for r in effective if r.accepted]
        counts = Counter(r.audit for r in accepted)
        cover_rows.append([algo, NAMES.get(lib, lib), by_case[cid], workers, len(tids),
            coverage([initial.get(t, Slot("not_run")) for t in tids]),
            coverage([retry.get(t, Slot("not_run")) for t in tids]), len(accepted),
            sum(finite(r.fit) for r in accepted), f"{counts['pass']}/{counts['reject']}/{counts['unknown']}", pending])
    chosen = {}
    for cell, candidates in selected.items():
        rank, text, fit, effective, pending = min(candidates, key=lambda v: v[0])
        if fit is None:
            all_rows = [r for item in candidates for r in item[3]]
            text, _ = table_cell(all_rows, rank[-1], sum(item[4] for item in candidates))
        elif any(item[4] for item in candidates) and not text.endswith("‡"):
            text += "‡"
        chosen[cell] = (text, fit)
        algo, lib, cid = cell
        accepted = [r for r in effective if r.accepted]
        audited = [r for r in accepted if r.audit == "pass"]
        def summary(key, slots, resource=False):
            values = [metric_value(r, key, resource=resource) for r in slots]
            available = [v for v in values if finite(v)]
            return f"{number(typical(available))} ({len(available)})" if available else "—"
        if accepted:
            q = []
            for key in ["skeleton_f1", "endpoint_shd", "sid_whydra"]:
                reference = "sid_reference" if key == "sid_whydra" else "reference"
                eligible = [r for r in audited if (r.quality or {}).get("validation", {}).get(reference, {}).get("value") is True
                            and (r.quality or {}).get("validation", {}).get(reference, {}).get("status") == "ok"]
                q.append(summary(key, eligible))
            quality_rows.append([algo, NAMES.get(lib, lib), by_case[cid], *q])
        if by_case[cid] in (100, 500):
            memory_rows.append([algo, NAMES.get(lib, lib), by_case[cid], *[summary(k, accepted, True)
                    for k in ("peak_pss_mib", "peak_rss_mib", "peak_accelerator_mib")]])
    fastest = {}
    for (algo, lib, cid), (_, fit) in chosen.items():
        if finite(fit):
            fastest[algo, cid] = min(fit, fastest.get((algo, cid), math.inf))
    times = []
    audit_rows = []
    for algo, lib in rows:
        values = []
        for cid in cases:
            text, fit = chosen.get((algo, lib, cid), ("—", None))
            values.append(f"**{text}**" if finite(fit) and fit == fastest[algo, cid] else text)
        times.append([algo, NAMES.get(lib, lib), *values])
        group = [slot for phase in (initial, retry) for tid, slot in phase.items()
                 if (tasks[tid]["algorithm"], tasks[tid]["library"]) == (algo, lib) and slot.measured and slot.status not in TIMEOUT]
        passed = sum(s.accepted and s.audit == "pass" for s in group)
        unknown = sum(s.accepted and s.audit == "unknown" for s in group)
        share = f"{passed/len(group):.1%} ({passed}/{len(group)})" if group else "—"
        audit_rows.append([algo, NAMES.get(lib, lib), share, unknown])
    hardware = (identity or retry_identity).get("hardware", {})
    dataset_digest = (identity or retry_identity).get("dataset_manifest_sha256", "unrecorded")
    gpu = ", ".join(hardware.get("gpus", [])) or "unrecorded"
    measured_initial = sum(s.measured for s in initial.values())
    measured_retry = sum(s.measured for s in retry.values())
    inferred = sum(s.status == "timeout_inferred" for s in retry.values())
    lines = ["# Mixed-graph CUDA benchmark", "",
        f"GPU receipt: {gpu}. Dataset manifest SHA-256: `{dataset_digest}`.", "",
        f"Measured full-graph attempts totaled {measured_initial} in the 30-minute phase and "
        f"{measured_retry} in the three-hour phase. The retry policy inferred {inferred} additional timeouts.", "",
        "Fit times use frozen inputs and fresh processes. Parentheses give requested CPU workers. "
        "Bold marks the fastest available median for an algorithm and input. "
        "Three-hour outcomes supersede the corresponding 30-minute repeat. "
        "The median uses runner-accepted graph outputs with a recorded fit time.", "",
        "† indicates an independently rejected graph among the selected configuration’s accepted repeats. "
        "? indicates an unresolved audit. ‡ marks a provisional cell with outstanding fits or retries. "
        "TMO means every recorded outcome timed out, including policy-inferred timeouts. "
        "× means a fit ran and no graph was accepted. — means no attempt or no measurement.", "",
        "## Table 2 · Fastest median fit in seconds", "",
        *md_table(["Algorithm", "Library", *case_headers], times), "",
        "## Table 3 · Independently valid graphs", "",
        "The denominator counts measured non-timeout attempts in both mixed-graph phases. "
        "Each phase contributes its own attempts. The unresolved column counts accepted graphs awaiting a conclusive audit.", "",
        *md_table(["Algorithm", "Library", "Audit passes / non-timeout attempts", "Unresolved"], audit_rows), "",
        "## Table 4 · Peak memory at 100 and 500 nodes", "",
        "Medians in MiB use runner-accepted repeats at the selected setting. "
        "The worker count is one in this sweep. Each value includes its measurement count. "
        "PSS and RSS describe the sampled process tree. GPU memory uses process-attributable NVML samples.", "",
        *md_table(["Algorithm", "Library", "Nodes", "PSS", "RSS", "GPU memory"], memory_rows), "",
        "## Graph quality at the selected setting", "",
        "Medians use independently validated predictions and the corresponding validated reference. "
        "Parentheses give the number of available values.", "",
        *md_table(["Algorithm", "Library", "Nodes", "Skeleton F1", "Endpoint SHD", "SIDWhydra"], quality_rows), "",
        "## Repeat coverage", "",
        "Each phase column lists recorded outcomes and policy skips. Effective counts keep one outcome per fit seed. "
        "An inferred timeout consumes no measured fit. Remaining counts include outstanding eligible retries.", "",
        *md_table(["Algorithm", "Library", "Nodes", "Workers", "Fit seeds", "30 min", "3 h", "Effective accepted",
                   "Timed accepted", "Audit pass/reject/unresolved", "Remaining"], cover_rows)]
    optional = skeleton or study / "skeleton"
    if optional.is_dir():
        dataset_file = next((study / d / "dataset-manifest.json" for d, _ in PHASES.values()
                             if (study / d / "dataset-manifest.json").exists()), None)
        if dataset_file is None:
            raise ValueError("Skeleton receipts require the paired dataset-manifest.json for verification")
        lines.extend(skeleton_table(optional, load(dataset_file)["cases"], tasks))
    return "\n".join(lines) + "\n"


def skeleton_table(directory, cases, tasks):
    rows = []
    for case in sorted(cases, key=lambda item: (item["variables"], item["id"])):
        seeds = {t["seed"] for t in tasks.values() if t["dataset_id"] == case["id"]}
        reads = []
        for seed in sorted(seeds):
            path = directory / case["id"] / f"repeat-{seed}" / "comparison.json"
            if not path.exists():
                continue
            receipt = load(path)
            if receipt["data_sha256"] != case["files"]["data.npy"] or receipt["repeat_seed"] != seed:
                raise ValueError(f"Wrong skeleton receipt for the dataset and seed: {path}")
            reads.append(receipt)
        for arm, name in (("cupc", "cuPC-S"), ("whydra", "Whydra CUDA")):
            outcomes = [r["records"][arm] for r in reads]
            accepted = [r for r in outcomes if r["status"] == "ok"]
            rows.append([case["variables"], name, len(seeds), len(outcomes), len(accepted),
                sum(r["status"] == "timeout" for r in outcomes), number(typical(r["seconds"] for r in accepted)),
                number(typical(r.get("metrics", {}).get("skeleton_f1") for r in accepted)),
                number(typical(r.get("metrics", {}).get("adjacency_shd") for r in accepted))])
    return ["", "## PC-stable skeleton only", "",
            "Times cover setup from loaded observations through a host skeleton. cuPC-S uses a conditioning-depth cap of 14. "
            "These medians and adjacency metrics refer to the skeleton stage.", "",
            *md_table(["Nodes", "Library", "Planned", "Recorded", "Accepted", "Timeout", "Median seconds", "Skeleton F1", "Adjacency SHD"], rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path, help="Size sweep output with results/ and optional retries/")
    parser.add_argument("--skeleton", type=Path, help="Optional skeleton/ directory from an independently archived run")
    parser.add_argument("--output", type=Path, help="Write UTF-8 Markdown here, or print to standard output")
    args = parser.parse_args()
    if args.skeleton and not args.skeleton.is_dir():
        parser.error("--skeleton must point at an existing skeleton/ directory")
    report = render(args.study, args.skeleton)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8")
        print(report, end="")


if __name__ == "__main__":
    main()
