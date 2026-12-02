"""Print a Markdown snapshot of the five-seed Eighonet benchmark to stdout."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(root):
    for path in (root / "metrics.json", root / "metrics/metrics.json", root / "attempts.json"):
        if path.exists():
            contents = read(path)
            rows = contents.get("attempts", []) if isinstance(contents, dict) else contents
            return [r for r in rows if r.get("current", True)]
    return [read(p) for p in sorted(root.glob("results/settings/*/record.json"))]


def normalized(record):
    task = record["task"]
    result = record.get("result", {})
    measured = record.get("resources", {})
    quality = record.get("quality", {})
    outcome = record.get("outcome", {})
    valid = outcome.get("valid") is True
    valid_reference = quality.get("validation", {}).get("reference", {}).get("status") == "ok"

    def metric(name):
        entry = quality.get("metrics", {}).get(name, {})
        return entry.get("value") if valid and valid_reference and entry.get("status") == "ok" else None

    row = {
        "library": task["library"], "algorithm": task["algorithm"], "dataset": task["dataset_id"],
        "status": record.get("raw_status", result.get("status", "not_run")),
        "graph_hash": record.get("graph_hash", result.get("graph_hash")),
        "valid": valid, "skeleton_f1": metric("skeleton_f1"), "endpoint_shd": metric("endpoint_shd"),
        "fit": measured.get("fit_seconds", {}).get("value", result.get("fit_seconds")),
        "wall": measured.get("wall_seconds", {}).get("value", result.get("total_seconds")),
    }
    # Use the graph seed's frozen bytes and the full fit settings to form pairs.
    row["pair_key"] = (task["dataset_id"], record.get("input_fingerprint"), task.get("seed"),
                       task["n_jobs"], json.dumps(task.get("parameters"), sort_keys=True),
                       json.dumps(task.get("limits"), sort_keys=True))
    return row


def show_median(values, places=3):
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return f"{median(values):.{places}f}" if values else "—"


def time_ratio(peer, cuda, name):
    a, b = peer[name], cuda[name]
    return a / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > 0 and b > 0 else None


def full_graphs(rows):
    print("## Full graph discovery\n")
    statuses = Counter(r["status"] for r in rows)
    if statuses:
        print("The snapshot contains " + ", ".join(f"{n} `{s}`" for s, n in sorted(statuses.items())) + " settings.\n")
    groups = defaultdict(list)
    for row in rows:
        groups[row["library"], row["algorithm"]].append(row)
    finished_groups = {k: v for k, v in groups.items() if any(r["status"] != "not_run" for r in v)}
    if not finished_groups:
        print("No completed discovery attempts were present in this snapshot.\n")
        return
    print("Times are medians over successful returns. Quality medians use predictions and references that passed the collector’s audits. Each graph counts once.\n")
    print("| Library | Algorithm | Returned | Fit (s) | End to end (s) | Audited F1 (n) | Audited endpoint SHD (n) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for (library, algorithm), attempts in sorted(finished_groups.items()):
        good = [r for r in attempts if r["status"] == "ok" and r["graph_hash"]]
        def q(name):
            scores = [r[name] for r in good if r[name] is not None]
            return f"{show_median(scores)} ({len(scores)})" if scores else "—"
        print(f"| {library} | {algorithm} | {len(good)}/5 | {show_median(r['fit'] for r in good)} "
              f"| {show_median(r['wall'] for r in good)} | {q('skeleton_f1')} | {q('endpoint_shd')} |")
    references = {(r["algorithm"], r["pair_key"]): r for r in rows if r["library"] == "whydra-cuda"
                  and r["status"] == "ok" and r["graph_hash"]}
    table = []
    for (library, algorithm), attempts in sorted(finished_groups.items()):
        if library == "whydra-cuda":
            continue
        pairs = [(r, references[algorithm, r["pair_key"]]) for r in attempts if r["status"] == "ok"
                 and r["graph_hash"] and (algorithm, r["pair_key"]) in references]
        if not pairs:
            continue
        fit = [v for p, c in pairs if (v := time_ratio(p, c, "fit")) is not None]
        wall = [v for p, c in pairs if (v := time_ratio(p, c, "wall")) is not None]
        audited = sum(p["valid"] and c["valid"] for p, c in pairs)
        same = sum(p["graph_hash"] == c["graph_hash"] for p, c in pairs)
        table.append(f"| {library} | {algorithm} | {show_median(fit, 2)} ({len(fit)}) "
                     f"| {show_median(wall, 2)} ({len(wall)}) | {same}/{len(pairs)} | {audited}/{len(pairs)} |")
    if table:
        print("\n### Paired elapsed times\n")
        print("Each ratio divides the peer’s time by Whydra CUDA’s time on the same input. Values above 1 favor Whydra CUDA. Ratios summarize finished, graph-returning pairs, including pairs awaiting audit.\n")
        print("| Peer | Algorithm | Median fit ratio (n) | Median end-to-end ratio (n) | Identical output | Both audited valid |")
        print("|---|---|---:|---:|---:|---:|")
        print("\n".join(table))
    print()


def skeletons(paths):
    seen = set()
    table = []
    for path in paths:
        info = read(path)
        dataset = info["dataset"]
        if dataset in seen:
            raise ValueError(f"Duplicate skeleton comparison for {dataset}")
        seen.add(dataset)
        c, w = (info["records"][name] for name in ("cupc", "whydra"))
        seconds = [show_median([r.get("seconds")]) for r in (c, w)]
        f1 = [show_median([r.get("metrics", {}).get("skeleton_f1")]) for r in (c, w)]
        difference = info.get("skeleton_symmetric_difference", "—")
        table.append(f"| {dataset} | {c['status']} / {w['status']} | {seconds[0]} / {seconds[1]} | "
                     f"{f1[0]} / {f1[1]} | {difference} |")
    if table:
        print("## GPU PC skeleton discovery\n")
        print("Each cell lists cuPC-S first and Whydra CUDA second. F1 scores compare undirected adjacencies against the frozen truth.\n")
        print("| Input | Status | Skeleton time (s) | Skeleton F1 | Differing adjacencies |")
        print("|---|---|---:|---:|---:|")
        print("\n".join(table))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Contains metrics.json, metrics/metrics.json, attempts.json or results/settings/")
    parser.add_argument("--skeleton-dir", type=Path, help="Directory holding per-seed comparison.json files")
    args = parser.parse_args()
    rows = [normalized(r) for r in records(args.directory)]
    keys = {(r["library"], r["algorithm"], r["dataset"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Multiple current fits per library, algorithm and graph; select a single run.")
    folder = args.skeleton_dir or (args.directory / "results/skeleton")
    print("# Whydra CUDA benchmark snapshot\n")
    full_graphs(rows)
    skeletons(sorted(folder.rglob("comparison.json")))


if __name__ == "__main__":
    main()
