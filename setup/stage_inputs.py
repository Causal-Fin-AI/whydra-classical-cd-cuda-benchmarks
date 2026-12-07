"""Bundle the classical CUDA study inputs on an authenticated workstation and install offline.

python setup/stage_inputs.py bundle --output whydra-inputs.zip --cache ./download-cache
python setup/stage_inputs.py install --bundle whydra-inputs.zip --root ./study

To rebuild from a verified download cache without network access, add --offline to bundle.
Only the four named archives are included. Dependencies and this repository travel separately.
"""
import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile


@dataclass(frozen=True)
class Source:
    name: str
    target: str
    repository: str
    revision: str
    sha256: str
    size: int
    method: str


SOURCES = (
    Source("classical-runner.tar.gz", "classical", "Causal-Fin-AI/whydra-classical-cd-benchmarks",
           "8932128f9155a799584cbf5709a716b81766e0ed",
           "82999615b15b4a147b7f94d33edc2094f0904177a480d1973226538112046fec", 244931, "github-api"),
    Source("whydra-source.tar.gz", "whydra", "sb-ai-lab/Whydra",
           "3aa91f720f9731fcc0d9c001309c34d2c63ec9c7",
           "252bcfa2b0529d4910d10b24186c9ffe78f4de22adb09735e400bc659858c7f6", 1116357, "codeload"),
    Source("metrics-v0.3.0.tar.gz", "metrics-source", "Causal-Fin-AI/whydra-benchmark-metrics",
           "33b0cedae10ad0df168f867ac66d68d7a4f25108",
           "d835602f2a818e1e6667c47fc6ce7c5542721b2aa59cbd592157199fb301f65c", 48289, "github-api"),
    Source("classical-100-layered-inputs.tar.gz", "datasets", "Causal-Fin-AI/whydra-classical-benchmarks",
           "classical-cpu-2026-11",
           "e000cf00cd6bdaf2be21529fd01f5c665b27e41a3708f9c1d4f873dc5e88acda", 89051205, "release"),
)
MANIFEST_SHA = "046906f5650d63ebf4e01aca44e0667be083b422db7aff7426a3ea16745ff565"


# SHA-256 of the sorted JSON path-to-SHA-256 map under the release's whydra/ directory.
WHYDRA_SOURCE_HASH = "18b158c9735cd313334921339297c20ddd5a238c940a80a895c8b13f058a9e3a"


def whydra_identity(root):
    """Check the staged source before building or resuming a Whydra study."""
    pin = next(s for s in SOURCES if s.target == "whydra")
    receipt = json.loads((root / "input-provenance.json").read_text(encoding="utf-8"))
    version = (root / "whydra/whydra/VERSION").read_text(encoding="ascii").strip()
    if version != "0.2.1" or [s for s in receipt["sources"] if s["target"] == "whydra"] != [vars(pin)]:
        raise ValueError("Whydra pin mismatch. Stage fresh inputs for 0.2.1 in a new study directory.")
    package = root / "whydra/whydra"
    files = {p.relative_to(package).as_posix(): checksum(p) for p in package.rglob("*")
             if p.suffix in (".py", ".cu", ".cuh", ".cpp", ".hpp", ".h")}
    if hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != WHYDRA_SOURCE_HASH:
        raise ValueError("Whydra sources differ from the pinned release")
    return {"version": version, "revision": pin.revision, "sha256": pin.sha256}


def whydra_run_identity(root):
    pin = whydra_identity(root)
    binary_dir = root / "whydra/whydra/algorithms/graph_core"
    binaries = {p.name: checksum(p) for p in binary_dir.iterdir() if p.suffix in (".pyd", ".so")}
    receipt = root / "setup-receipts/whydra-build.json"
    if receipt.exists() or os.name == "nt":
        build = json.loads(receipt.read_text(encoding="utf-8"))
        if build.get("whydra") != pin or build.get("extensions") != binaries:
            raise ValueError("Whydra binaries differ from the pinned build. Rebuild in a fresh directory.")
    return {**pin, "extensions": binaries}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, source):
    if path.stat().st_size != source.size or checksum(path) != source.sha256:
        raise ValueError(f"{path} differs from pinned SHA-256 {source.sha256}")


def prepare(cache, source, offline):
    path = cache / source.name
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f"Missing offline input: {path}")
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            downloaded = Path(tmp) / source.name
            if source.method == "release":
                subprocess.run(["gh", "release", "download", source.revision, "--repo", source.repository,
                                "--pattern", source.name, "--dir", tmp], check=True)
            elif source.method == "github-api":
                with downloaded.open("wb") as stream:
                    subprocess.run(["gh", "api", f"repos/{source.repository}/tarball/{source.revision}"],
                                   check=True, stdout=stream)
            else:
                url = f"https://codeload.github.com/{source.repository}/tar.gz/{source.revision}"
                with urlopen(url, timeout=120) as response, downloaded.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            verify(downloaded, source)
            downloaded.replace(path)
    else:
        verify(path, source)
    return path


def bundle(output, cache, offline):
    cache.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.resolve() in {(cache / item.name).resolve() for item in SOURCES}:
        raise ValueError("Bundle output would replace a cached input archive.")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "bundle.zip"
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_STORED) as archive:
            for item in SOURCES:
                source = prepare(cache, item, offline)
                # Retain exactly these archives. Stable ZIP metadata makes identical bundles on Windows and POSIX.
                info = zipfile.ZipInfo(item.name, (1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                with source.open("rb") as reader, archive.open(info, "w") as writer:
                    shutil.copyfileobj(reader, writer)
        if output.exists():
            if checksum(output) != checksum(pending):
                raise FileExistsError(f"A different file already occupies {output}")
        else:
            pending.replace(output)
    print(f"{checksum(output)}  {output}")


def open_bundle(path, cache):
    expected = {item.name for item in SOURCES}
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError("Bundle must contain exactly the four named input archives.")
        for item in SOURCES:
            info = archive.getinfo(item.name)
            if info.file_size != item.size:
                raise ValueError(f"Unexpected size in bundle for {item.name}")
            with archive.open(info) as reader, (cache / item.name).open("wb") as writer:
                shutil.copyfileobj(reader, writer)
            verify(cache / item.name, item)


def portable_parts(name):
    parts = PurePosixPath(name).parts
    if not parts or PurePosixPath(name).is_absolute():
        raise ValueError(f"Invalid archive path: {name!r}")
    for part in parts:
        if (part in {"..", "."} or part.lower() == ".git" or PureWindowsPath(part).is_reserved()
                or part.endswith((" ", ".")) or any(c in part for c in '<>:"|?*\\')
                or any(ord(c) < 32 for c in part)):
            raise ValueError(f"Unsafe or non-portable archive path: {name!r}")
    return parts


def unpack(source, destination):
    destination.mkdir()
    prefix = None
    with tarfile.open(source, "r:gz") as archive:
        for entry in archive:
            parts = portable_parts(entry.name)
            if prefix is None:
                prefix = parts[0]
            if parts[0] != prefix or not (entry.isdir() or entry.isreg()):
                raise ValueError(f"Unexpected archive member: {entry.name}")
            target = destination.joinpath(*parts[1:])
            if entry.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(entry) as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
            if os.name != "nt":
                target.chmod(0o755 if entry.mode & 0o111 else 0o644)


def verify_datasets(data):
    path = data / "manifest.json"
    if checksum(path) != MANIFEST_SHA:
        raise ValueError("The frozen layered manifest SHA-256 differs from the reference study.")
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    for case in cases:
        for name, digest in case["files"].items():
            file = data.joinpath(*portable_parts(case["path"]), *portable_parts(name))
            if checksum(file) != digest:
                raise ValueError(f"Frozen dataset checksum mismatch: {case['id']}/{name}")
    return len(cases)


def existing_matches(source, target):
    if target.is_symlink() or source.is_dir() != target.is_dir():
        return False
    if source.is_file():
        return target.is_file() and checksum(source) == checksum(target)
    return all(existing_matches(item, target / item.name) for item in source.iterdir())


@contextmanager
def install_lock(root):
    # The OS releases this lock if the unpacker exits or a workstation is restarted.
    with (root / ".stage_inputs.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def install(root, cache, archive):
    root.mkdir(parents=True, exist_ok=True)
    with install_lock(root), tempfile.TemporaryDirectory(dir=root) as tmp:
        scratch = Path(tmp)
        if archive is not None:
            cache = scratch / "downloads"
            cache.mkdir()
            open_bundle(archive, cache)
        for item in SOURCES:
            path = cache / item.name
            verify(path, item)
            unpack(path, scratch / item.target)
        count = verify_datasets(scratch / "datasets")
        metrics_name = next(s.name for s in SOURCES if s.target == "metrics-source")
        shutil.copyfile(cache / metrics_name, scratch / metrics_name)
        receipt = {"schema": 1, "dataset_manifest_sha256": MANIFEST_SHA, "datasets": count,
                   "sources": [vars(item) for item in SOURCES]}
        (scratch / "input-provenance.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        names = [s.target for s in SOURCES] + [metrics_name, "input-provenance.json"]
        for name in names:
            target = root / name
            if (target.exists() or target.is_symlink()) and not existing_matches(scratch / name, target):
                raise FileExistsError(f"Existing study input differs from its pin: {target}")
        for name in names:
            if not (root / name).exists():
                (scratch / name).rename(root / name)
    print(f"Verified and installed {count} frozen layered graphs and all pinned sources under {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("bundle", help="Download or reuse checked archives and write a portable ZIP.")
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--cache", type=Path, help="Reuse a download directory; default is temporary.")
    pack.add_argument("--offline", action="store_true", help="Require all four archives to be present in --cache.")
    unpacker = actions.add_parser("install", help="Verify and unpack existing inputs without network access.")
    choices = unpacker.add_mutually_exclusive_group(required=True)
    choices.add_argument("--bundle", type=Path)
    choices.add_argument("--cache", type=Path)
    unpacker.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "bundle":
        if args.offline and args.cache is None:
            parser.error("--offline requires --cache")
        with ExitStack() as stack:
            cache = args.cache or Path(stack.enter_context(tempfile.TemporaryDirectory()))
            bundle(args.output, cache, args.offline)
    else:
        install(args.root, args.cache, args.bundle)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
