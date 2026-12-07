"""Prepare the Eighonet CUDA study under a private Windows workspace.

Stage inputs first with stage_inputs.py. Run with the 64-bit CPython 3.11
interpreter to use for all environments. For example:

  py -3.11 setup/prepare_windows.py --root .
  py -3.11 setup/prepare_windows.py --root . --only whydra cupc metrics

The original GPU was an RTX 5090 (sm_120). PyTorch requires a compatible
NVIDIA driver. Native builds require the x64 Visual Studio 2022 C++ tools.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import zipfile

from stage_inputs import checksum, verify_datasets, whydra_identity


NVIDIA = "https://developer.download.nvidia.com/compute/cuda/redist/"
MANIFEST_SHA = "249e28a83008d711d5f72880541c8be6253f6d61608461de4fcb715554a6cf17"
COMPONENTS = ("cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_nvtx", "cuda_profiler_api",
              "libcublas", "libcusparse", "libcusolver", "libcurand")
JAVA_URL = "https://cdn.azul.com/zulu/bin/zulu21.54.201-ca-jre21.0.13.1-win_x64.zip"
JAVA_SHA = "888995f738298e22c34c3e4bf72230573360e4b63a19455ec76c0bf59235a972"
JAVA_RECEIPT = "https://api.azul.com/metadata/v1/zulu/packages/b74183d9-e32f-4ba4-a923-9420a32566bd"
TORCH = "2.11.0+cu128"
PEERS = ("causal-learn", "andrey", "gcastle", "pgmpy", "tetrad")
STAGES = ("cuda", "whydra", "cupc", "metrics", "java", *PEERS, "andrey-cuda", "r")


def save(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as out:
        json.dump(value, out, indent=2)
        out.write("\n")
    Path(out.name).replace(path)


def fetch(url, cache, expected):
    path = cache / url.rsplit("/", 1)[1]
    if path.exists() and checksum(path) == expected:
        return path
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / path.name
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=180) as src, part.open("wb") as out:
            shutil.copyfileobj(src, out, 1024 * 1024)
        if checksum(part) != expected:
            raise ValueError(f"SHA-256 mismatch for {url}")
        part.replace(path)
    return path


def extract_zip(archive, destination, *, headers_only=False):
    """Drop the vendor archive's single top-level directory."""
    roots = set()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            path = PurePosixPath(member.filename)
            if (path.is_absolute() or "\\" in member.filename or any(
                    part == ".." or ":" in part or PureWindowsPath(part).is_reserved() for part in path.parts)):
                raise ValueError(f"Unexpected member in {archive.name}: {member.filename}")
            roots.add(path.parts[0])
            parts = path.parts[1:]
            if not parts or member.is_dir() or (headers_only and parts[0] != "include"):
                continue
            target = destination.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as stream, target.open("wb") as out:
                shutil.copyfileobj(stream, out, 1024 * 1024)
    if len(roots) != 1:
        raise ValueError(f"Expected a single archive root in {archive.name}")


def output(command, **kwargs):
    return subprocess.check_output(command, text=True, errors="replace", stderr=subprocess.STDOUT, **kwargs).strip()


def toolkit(root, cache, receipts):
    manifest = json.loads(fetch(NVIDIA + "redistrib_12.8.1.json", cache, MANIFEST_SHA).read_bytes())
    target = root / "cuda128"
    receipt = receipts / "cuda.json"
    if not receipt.exists():
        target.mkdir(exist_ok=True)
        components = {}
        for name in COMPONENTS:
            item = manifest[name]["windows-x86_64"]
            archive = fetch(NVIDIA + item["relative_path"], cache, item["sha256"])
            extract_zip(archive, target, headers_only=name.startswith("lib"))
            components[name] = item
        save(receipt, {"manifest_sha256": MANIFEST_SHA, "components": components})
    nvcc = target / "bin/nvcc.exe"
    if "V12.8.93" not in output([nvcc, "--version"]):
        raise RuntimeError(f"Expected NVIDIA nvcc V12.8.93 in {target}")
    return target


def java_runtime(root, cache, receipts):
    target = root / "java21"
    archive = fetch(JAVA_URL, cache, JAVA_SHA)
    if not (receipts / "java.json").exists():
        extract_zip(archive, target)
    version = output([target / "bin/java.exe", "-version"])
    if "21.0.13.1" not in version:
        raise RuntimeError(f"Unexpected Java runtime: {version}")
    save(receipts / "java.json", {"metadata": JAVA_RECEIPT, "url": JAVA_URL,
                                  "sha256": JAVA_SHA, "version": version})
    return target


def compiler_environment(cuda, arch, jobs):
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    install = output([vswhere, "-latest", "-version", "[17.0,18.0)", "-products", "*", "-requires",
                      "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])
    vcvars = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vcvars.is_file():
        raise RuntimeError("Visual Studio 2022 x64 C++ build tools are required")
    shell = os.environ.get("COMSPEC", "cmd.exe")
    block = subprocess.check_output(f'"{shell}" /d /u /c call "{vcvars}" >nul && set')
    env = {}
    for line in block.decode("utf-16le").splitlines():
        key, sep, value = line.partition("=")
        if sep and key:
            env[key.upper()] = value
    env.update(CUDA_HOME=str(cuda), CUDA_PATH=str(cuda), TORCH_CUDA_ARCH_LIST=arch,
               MAX_JOBS=str(jobs), WHYDRA_BUILD_NATIVE="required", WHYDRA_BUILD_CUDA="1",
               DISTUTILS_USE_SDK="1", PYTHONUTF8="1", PYTHONNOUSERSITE="1",
               CL=(env.get("CL", "") + " /Zc:preprocessor /DUSE_CUDA").strip(),
               NVCC_PREPEND_FLAGS=(env.get("NVCC_PREPEND_FLAGS", "") + " -DUSE_CUDA").strip())
    env["PATH"] = str(cuda / "bin") + os.pathsep + env["PATH"]
    return env


def environment(root, name, inherit):
    directory = root / "venvs" / name
    python = directory / "Scripts/python.exe"
    if not python.is_file():
        command = [sys.executable, "-m", "venv"]
        if inherit:
            command.append("--system-site-packages")
        subprocess.run([*command, directory], check=True)
    cfg = (directory / "pyvenv.cfg").read_text(encoding="utf-8").lower()
    if f"include-system-site-packages = {str(inherit).lower()}" not in cfg:
        raise ValueError(f"{directory} was created with different isolation settings")
    if inherit:
        # A child venv normally sees system packages, even if its parent is a
        # separate venv. Add the explicitly selected parent only in opt-in mode.
        import sysconfig
        site = directory / "Lib/site-packages"
        (site / "study-parent.pth").write_text(sysconfig.get_paths()["purelib"] + "\n", encoding="utf-8")
    return python


def pip(python, env, *args):
    subprocess.run([python, "-m", "pip", "--disable-pip-version-check", *args], env=env, check=True)


def install_pins(python, name, env_dir, env):
    lines = (env_dir / "locks" / f"{name}.in").read_text().splitlines()
    pins = [line.strip() for line in lines if line.strip() and not line.startswith(("#", "torch @ "))]
    if name == "whydra":
        # Eighonet built the native extensions with these Windows build tools.
        pins = [p for p in pins if not p.startswith("setuptools==")] + ["setuptools==79.0.1"]
    pip(python, env, "install", *pins)


def install_torch(python, env, inherited):
    if not inherited:
        pip(python, env, "install", "--index-url", "https://download.pytorch.org/whl/cu128", f"torch=={TORCH}")
    code = "import torch; print(torch.__version__, torch.version.cuda)"
    detected = output([python, "-c", code], env=env)
    if detected != f"{TORCH} 12.8":
        raise RuntimeError(f"Expected torch {TORCH} with CUDA 12.8, found {detected}")


def metrics_package(root, env_dir):
    pin = json.loads((env_dir / "metrics-source.json").read_bytes())
    archive = root / "metrics-v0.3.0.tar.gz"
    if checksum(archive) != pin["archive_sha256"]:
        raise ValueError("Pinned metrics archive checksum differs")
    return archive


def whydra(root, python, cuda_env, receipts):
    env = dict(cuda_env)
    env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]
    source = root / "whydra"
    pin = whydra_identity(root)
    # The runner imports the pinned checkout via PYTHONPATH. Build both CPU and
    # CUDA extensions in that checkout, exactly as on the Eighonet worker.
    subprocess.run([python, "setup.py", "build_ext", "--inplace"], cwd=source, env=env, check=True)
    probe = ("import json,torch,whydra; from whydra.algorithms.graph_core import _cuda,_whydra_rai_host,_fisher_native; "
             "_cuda.preload(); print(json.dumps(dict(torch=str(torch.__version__), "
             "version=whydra.__version__, loaded=whydra.__file__, "
             "capability=torch.cuda.get_device_capability(), device=torch.cuda.get_device_name())))")
    info = json.loads(output([python, "-c", probe], cwd=source, env=env).splitlines()[-1])
    if (info["version"].removesuffix("+source") != pin["version"] or
            Path(info["loaded"]).resolve() != (source / "whydra/__init__.py").resolve()):
        raise RuntimeError(f"Unexpected Whydra installation: {info['version']} at {info['loaded']}")
    built = {p.name: checksum(p) for p in (source / "whydra/algorithms/graph_core").glob("*.pyd")}
    if len(built) < 9:
        raise RuntimeError("Expected eight Whydra CUDA modules and the CPU native extension")
    save(receipts / "whydra-build.json", dict(gpu=info, whydra=pin, extensions=built,
         arch=env["TORCH_CUDA_ARCH_LIST"], cl=env["CL"], nvcc_flags=env["NVCC_PREPEND_FLAGS"],
         compiler=shutil.which("cl.exe", path=env["PATH"]), nvcc=output([Path(env["CUDA_HOME"]) / "bin/nvcc.exe", "--version"])))


def install_tetrad(root, python, env_dir, java, cache, env, receipts):
    packages = json.loads((env_dir / "sources.json").read_bytes())["packages"]
    pin = next(p for p in packages if p["name"] == "py-tetrad")
    url = f'https://codeload.github.com/{pin["repository"]}/tar.gz/{pin["revision"]}'
    archive = fetch(url, cache, pin["sha256"])
    # codeload's download path ends in a revision. pip uses conventional
    # archive suffixes to recognize a local source distribution.
    named = cache / pin["file"]
    if not named.exists() or checksum(named) != pin["sha256"]:
        shutil.copyfile(archive, named)
    pip(python, env, "install", "--no-build-isolation", "--constraint", str(env_dir / "locks/tetrad.in"), str(named))
    probe = ("import hashlib,importlib.util,jpype,pathlib; "
             "spec=importlib.util.find_spec('pytetrad'); "
             "jar,=pathlib.Path(next(iter(spec.submodule_search_locations))).glob('resources/*.jar'); "
             "print(hashlib.sha256(jar.read_bytes()).hexdigest()); "
             "import jpype.imports; from tetrad_import import register; register(); "
             "jpype.startJVM(classpath=[str(jar)]); from pytetrad.tools.TetradSearch import TetradSearch; "
             "jpype.JClass('edu.cmu.tetrad.util.RandomUtil')")
    java_env = dict(env, JAVA_HOME=str(java), PYTHONPATH=str(root / "runner_impl"))
    jar_sha = output([python, "-c", probe], env=java_env).splitlines()
    if pin["jar_sha256"] not in jar_sha:
        raise ValueError("Installed Tetrad JAR differs from the classical benchmark")
    save(receipts / "tetrad.json", {"revision": pin["revision"], "source_sha256": pin["sha256"],
                                    "jar_sha256": pin["jar_sha256"], "java": str(java)})


@contextmanager
def locked(path):
    import msvcrt
    with path.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def prepare(args):
    root = args.root.resolve()
    env_dir = root / "classical/benchmarking/synthetic/env"
    verify_datasets(root / "datasets")
    metrics = metrics_package(root, env_dir)
    cache = root / "setup-cache"
    receipts = root / "setup-receipts"
    for directory in (cache, receipts):
        directory.mkdir(exist_ok=True)
    env = dict(os.environ, PIP_CACHE_DIR=str(cache / "pip"), PYTHONUTF8="1",
               PYTHONNOUSERSITE="1", PIP_REQUIRE_VIRTUALENV="1")
    config_path = root / "interpreters.json"
    stages = set(args.only or STAGES)
    with locked(root / ".prepare_windows.lock"):
        config = json.loads(config_path.read_bytes()) if config_path.exists() else {}
        if stages.intersection({"cuda", "whydra", "cupc"}):
            cuda = toolkit(root, cache, receipts)
        if stages.intersection({"whydra", "cupc"}):
            build_env = compiler_environment(cuda, args.arch, args.jobs)
        if stages.intersection({"java", "tetrad"}):
            java = java_runtime(root, cache, receipts)
        for name in ("whydra", "metrics", *PEERS, "andrey-cuda"):
            if name not in stages:
                continue
            inherited = args.inherit_torch and name in {"whydra", "gcastle", "andrey-cuda"}
            python = environment(root, name, inherited)
            if name in {"whydra", "gcastle", "andrey-cuda"}:
                install_torch(python, env, inherited)
            install_pins(python, "andrey" if name == "andrey-cuda" else name, env_dir, env)
            if name in {"whydra", "metrics"}:
                pip(python, env, "install", "--no-build-isolation", str(metrics))
            if name == "whydra":
                pip(python, env, "install", "ninja==1.13.2", "nvidia-ml-py==13.615.71")
                whydra(root, python, build_env, receipts)
            if name == "tetrad":
                install_tetrad(root, python, env_dir, java, cache, env, receipts)
            packages = json.loads(output([python, "-m", "pip", "--disable-pip-version-check", "list",
                                          "--format=json"], env=env))
            save(receipts / f"{name}-packages.json", {"python": output([python, "--version"]),
                 "inherited_site_packages": inherited, "packages": packages})
            config[name] = str(python)
            if name == "whydra":
                config.update({"whydra-cuda": str(python), "whydra-cpu": str(python)})
            save(config_path, config)
        if "cupc" in stages:
            target = root / "baseline_impl/Skeleton.dll"
            subprocess.run([sys.executable, root / "baseline_impl/build_cupc.py", "--nvcc", cuda / "bin/nvcc.exe",
                            "--arch", "sm_" + args.arch.replace(".", ""), "--output", target], env=build_env, check=True)
            config["cupc"] = str(target)
            save(config_path, config)
        if "r" in stages:
            r_root = root / "R-study"
            subprocess.run([sys.executable, root / "baseline_impl/setup_r_windows.py", "--root", r_root,
                            "--lock", env_dir / "r-sources.json"], env=env, check=True)
            rscript = str(r_root / "R-4.5.2/bin/Rscript.exe")
            config.update({"pcalg": rscript, "bnlearn-r": rscript})
            save(config_path, config)
    print(f"Prepared {', '.join(sorted(stages))}. Receipts are in {receipts}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Workspace with staged inputs and study scripts")
    parser.add_argument("--only", choices=STAGES, nargs="+", help="Prepare selected components and their toolchains")
    parser.add_argument("--arch", default="12.0", help="GPU compute capability, for example 12.0 for RTX 5090")
    parser.add_argument("--jobs", type=int, default=2, help="Maximum parallel compiler processes")
    parser.add_argument("--inherit-torch", action="store_true", help="Reuse matching torch and dependencies from the setup interpreter for Whydra and gCastle")
    args = parser.parse_args()
    import re
    if os.name != "nt" or sys.maxsize <= 2**32 or sys.version_info[:2] != (3, 11):
        parser.error("Use a native Windows x64 CPython 3.11 interpreter (Eighonet used 3.11.17)")
    if args.jobs < 1 or not re.fullmatch(r"[1-9][0-9]*\.[0-9]", args.arch):
        parser.error("Expected --jobs >= 1 and a numeric compute capability such as 12.0")
    prepare(args)


if __name__ == "__main__":
    main()
