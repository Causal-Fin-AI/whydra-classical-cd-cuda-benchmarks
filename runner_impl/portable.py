"""Small host-specific primitives for driving the unchanged benchmark on Windows."""
import contextlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent
MANIFEST_SHA = "046906f5650d63ebf4e01aca44e0667be083b422db7aff7426a3ea16745ff565"


def benchmark_path(root):
    path = root / "classical" / "benchmarking" / "synthetic"
    if not (path / "collect_metrics.py").is_file():
        raise FileNotFoundError(path / "collect_metrics.py")
    sys.path.insert(0, str(path))
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def executable(root, config, key):
    value = config.get(key)
    if not value and key.startswith("whydra-"):
        value = config.get("whydra")
    return root / value if value else None


def acquire(stream):
    if os.name == "nt":
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        acquire(lock)
        yield


def fit_environment(root, library, cpu_index):
    # cli 3.6.6 reads PROCESSOR_ARCHITECTURE in its Windows shutdown finalizer.
    keys = {"PROCESSOR_ARCHITECTURE", "PROCESSOR_ARCHITEW6432",
            "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "USERPROFILE", "APPDATA",
            "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "TEMP", "TMP",
            "HOME", "LANG", "LC_ALL", "JAVA_HOME", "R_HOME", "R_LIBS_USER", "R_LIBS_SITE",
            "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "CUDA_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "CUDA_MODULE_LOADING"}
    env = {key: value for key, value in os.environ.items() if key.upper() in keys}
    env.update(PYTHONUNBUFFERED="1", PYTHONHASHSEED="0", PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               WHYDRA_STUDY_CPU=str(cpu_index) if cpu_index is not None else "")
    if library.startswith("whydra-"):
        env["PYTHONPATH"] = str(root / "whydra")
    if library not in {"whydra-cuda", "andrey-cuda"}:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env
