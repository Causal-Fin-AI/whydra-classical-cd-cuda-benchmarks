"""Run the five-seed Eighonet study serially and score at each checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "runner_impl"
LIBRARIES = ("whydra-cuda", "whydra-cpu", "causal-learn", "tetrad", "andrey",
             "gcastle", "pgmpy", "bnlearn-r", "pcalg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-libraries", nargs="+", choices=LIBRARIES,
                        help="Also replay finalized failures for these libraries; archives original attempts.")
    parser.add_argument("--retry-skeletons", action="store_true", help="Replay incomplete cuPC/Whydra pairs.")
    args = parser.parse_args()
    import psutil
    sys.path.insert(0, str(SCRIPTS))
    from portable import locked

    config = json.loads((ROOT / "interpreters.json").read_text())
    coordinator = ROOT / config["whydra"]
    metrics = ROOT / config["metrics"]
    runtime = dict(os.environ, PYTHONUTF8="1", JAVA_HOME=str(ROOT / "java21"),
                   R_HOME=str(ROOT / "R-study/R-4.5.2"), R_LIBS_USER=str(ROOT / "R-study/library"),
                   CUDA_HOME=str(ROOT / "cuda128"), CUDA_PATH=str(ROOT / "cuda128"))
    runtime["PATH"] = os.pathsep.join([str(ROOT / "cuda128/bin"), str(ROOT / "java21/bin"), runtime["PATH"]])
    status_path = ROOT / "queue-status.json"

    def status(phase, **details):
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(phase=phase, pid=os.getpid(), updated=time.time(), **details), indent=2))
        tmp.replace(status_path)

    def step(phase, python, script, *options):
        status(phase)
        print(time.asctime(), phase, flush=True)
        subprocess.run([str(python), "-u", str(SCRIPTS / script), *options], cwd=ROOT, env=runtime, check=True)

    def fits(phase, libraries, *options):
        retry = set(args.retry_libraries or [])
        for rerun in (False, True):
            group = [lib for lib in libraries if (lib in retry) == rerun]
            if group:
                flags = ["--retry-failed"] if rerun else []
                step(phase, coordinator, "launch.py", "--only", *group, *options, *flags)

    def score(phase):
        step(phase, metrics, "score.py")

    with locked(ROOT / "results/queue.lock"):
        try:
            fits("Seed 0 CUDA and causal-learn pilot", ["whydra-cuda", "causal-learn"], "--seeds", "0")
            parent = psutil.Process()
            original = parent.cpu_affinity()
            parent.cpu_affinity([original[0]])
            try:
                flags = ["--retry-failed"] if args.retry_skeletons else []
                step("Paired CUDA skeletons across five graphs", coordinator, "skeletons.py", *flags)
            finally:
                parent.cpu_affinity(original)
            fits("Five-seed CUDA and causal-learn fits", ["whydra-cuda", "causal-learn"])
            score("First full-metric collection")
            fits("Python and Java references", ["whydra-cpu", "tetrad", "andrey", "gcastle", "pgmpy"])
            fits("R PC references", ["bnlearn-r", "pcalg"], "--algorithms", "PC")
            score("Full metrics before the long R FCI fits")
            fits("R FCI reference", ["pcalg"], "--algorithms", "FCI")
            score("Final full-metric collection")
            progress = json.loads((ROOT / "results/progress.json").read_text())
            status("finished" if progress["completed"] == progress["total"] else "partial", progress=progress)
        except BaseException as error:
            status("stopped", error=repr(error))
            raise


if __name__ == "__main__":
    main()
