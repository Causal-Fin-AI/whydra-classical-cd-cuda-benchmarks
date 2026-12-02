"""Stage the six mixed SCMGen datasets used for the Lotus node-count tables.

Install a compact transport bundle offline:
  python setup/stage_paper_inputs.py install --bundle mixed-paper-inputs.zip --output mixed-paper-inputs

Recreate from source archives on an authenticated workstation:
  gh release download demo-cpu-review-v1 -R Causal-Fin-AI/whydra-classical-cd-benchmarks --pattern whydra-seed0-mixed-inputs.tar.gz
  python setup/stage_paper_inputs.py replay --classical STUDY/classical --core-python CORE_PYTHON --pag-python TETRAD_PYTHON --output supplemental
  python setup/stage_paper_inputs.py build --release-archive whydra-seed0-mixed-inputs.tar.gz --supplement supplemental --output mixed-paper-inputs
  python setup/stage_paper_inputs.py bundle --inputs mixed-paper-inputs --output mixed-paper-inputs.zip

Replay requires the classical generator environment (Python 3.12.12, SCMGen 972c3c87,
the dependencies in classical/benchmarking/synthetic/env/locks/core.txt) and the study's
pinned Tetrad environment with Java 21. Set JAVA_HOME for the latter. An offline supplied
copy of the pinned generate.py may be passed to replay with --generator-file. All other
subcommands use Python's standard library. The committed manifest binds exact file bytes.
"""
import argparse
import ast
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from stage_inputs import checksum, existing_matches, portable_parts

PINNED_MANIFEST = Path(__file__).with_name("paper-input-manifest.json")
MANIFEST_SHA = "8f9245025e4a1e25494d928ad09ab7671289d6bcb29bd45af689b12135b24c62"
GENERATED = {150, 250}


def manifest():
    if checksum(PINNED_MANIFEST) != MANIFEST_SHA:
        raise ValueError("Pinned paper input manifest SHA-256 mismatch.")
    return json.loads(PINNED_MANIFEST.read_bytes())


def check(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"{path} differs from its pinned SHA-256 {expected}")


def paths(case):
    return {f"{case['path']}/{name}": expected for name, expected in case["files"].items()}


def validate(directory):
    check(directory / "manifest.json", MANIFEST_SHA)
    for case in manifest()["cases"]:
        for name, expected in paths(case).items():
            check(directory / name, expected)


@contextmanager
def publish(output):
    """Populate and verify a fresh tree before exposing it at the requested destination."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "datasets"
        pending.mkdir()
        shutil.copyfile(PINNED_MANIFEST, pending / "manifest.json")
        yield pending
        validate(pending)
        if output.exists():
            if not existing_matches(pending, output):
                raise FileExistsError(f"Existing data differs from this study: {output}")
        else:
            pending.rename(output)
    print(f"Verified six fixed graph-seed inputs at {output} (manifest {MANIFEST_SHA}).")


def read_frozen(archive, target, cases):
    check(archive, manifest()["paper_provenance"]["release_archive_sha256"])
    selected = {f"datasets/{name}": name for case in cases for name in paths(case)}
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            relative = selected.pop(member.name, None)
            if relative is None:
                continue
            if not member.isreg():
                raise ValueError(f"Unexpected member {member.name}")
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as reader, path.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
    if selected:
        raise ValueError(f"Release archive lacks {sorted(selected)}")


def copy_reconstructed(supplement, target, case):
    for name in paths(case):
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.name not in {"recipe.json", "truth_pag_provenance.json"}:
            shutil.copyfile(supplement / name, destination)
            continue
        data = json.loads((supplement / name).read_bytes())
        for field in ("generation_seconds", "conversion_seconds", "truth_seconds", "truth_peak_rss_bytes"):
            data.pop(field, None)
        destination.write_bytes((json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def build(archive, supplement, output):
    cases = manifest()["cases"]
    with publish(output) as target:
        read_frozen(archive, target, [case for case in cases if case["variables"] not in GENERATED])
        for case in cases:
            if case["variables"] in GENERATED:
                copy_reconstructed(supplement, target, case)


def replay(classical, core_python, pag_python, output, generator_file):
    provenance = manifest()["paper_provenance"]
    bench = classical / "benchmarking/synthetic"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        script = root / "generate.py"
        if generator_file:
            shutil.copyfile(generator_file, script)
        else:
            revision = provenance["generator_commit"]
            location = f"repos/{provenance['generator_repository']}/contents/benchmarking/synthetic/generate.py?ref={revision}"
            with script.open("wb") as stream:
                subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.raw+json", location],
                               stdout=stream, check=True)
        generator = manifest()["generator"]
        check(script, generator["source_sha256"])
        for name, pin in (("graphs.py", "graph_code_sha256"), ("pag_truth.py", "pag_code_sha256")):
            check(bench / name, generator[pin])
            shutil.copyfile(bench / name, root / name)
        (root / "env").mkdir()
        shutil.copyfile(bench / "env/sources.json", root / "env/sources.json")
        subprocess.run([str(core_python), str(script), "--config", str(bench / "configs/data.json"),
                        "--suites", "scaling", "--sizes", "150", "250", "--seeds", "0", "--rows", "10000",
                        "--pag-python", str(pag_python), "--output", str(output)], check=True)
    for case in manifest()["cases"]:
        if case["variables"] in GENERATED:
            for name in ("data.npy", "adjacency.npy", "column-order.npy", "truth_cpdag.json", "truth_pag.json"):
                check(output / case["path"] / name, case["files"][name])


def compact_members(cases):
    return ["manifest.json"] + sorted(name for case in cases for name in paths(case)
                                     if not name.endswith("/data.csv"))


def bundle(inputs, output, supplement_only):
    validate(inputs)
    cases = [case for case in manifest()["cases"] if not supplement_only or case["variables"] in GENERATED]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "inputs.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name in compact_members(cases):
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                with (inputs / name).open("rb") as reader, archive.open(info, "w") as writer:
                    shutil.copyfileobj(reader, writer)
        if output.exists():
            if checksum(output) != checksum(path):
                raise FileExistsError(f"Destination already contains a different archive: {output}")
        else:
            path.replace(output)
    print(f"{checksum(output)}  {output}  ({output.stat().st_size} bytes)")


def write_csv(folder, case):
    """Recreate NumPy %.17g CSV verbatim using the frozen ordered float64 rows."""
    n = case["variables"]
    with (folder / "data.npy").open("rb") as reader, (folder / "data.csv").open("wb") as writer:
        if reader.read(8) != b"\x93NUMPY\x01\x00":
            raise ValueError("Expected the pinned NumPy v1 data header.")
        size, = struct.unpack("<H", reader.read(2))
        header = ast.literal_eval(reader.read(size).decode("ascii").strip())
        if header != {"descr": "<f8", "fortran_order": False, "shape": (case["rows"], n)}:
            raise ValueError("Unsupported data dtype, dimensions or strides.")
        row = struct.Struct(f"<{n}d")
        fmt = ",".join(["%.17g"] * n) + "\n"
        writer.write((",".join(case["nodes"]) + "\n").encode("ascii"))
        for _ in range(case["rows"]):
            writer.write((fmt % row.unpack(reader.read(row.size))).encode("ascii"))
        if reader.read(1):
            raise ValueError("Unexpected trailing data in NumPy file.")
    check(folder / "data.csv", case["files"]["data.csv"])


def install(archive, output, release_archive):
    cases = manifest()["cases"]
    with publish(output) as target, zipfile.ZipFile(archive) as source:
        provided = cases if release_archive is None else [case for case in cases if case["variables"] in GENERATED]
        expected = compact_members(provided)
        if sorted(source.namelist()) != sorted(expected):
            raise ValueError("Bundle inventory differs from the selected study; pass --release-archive for a supplement-only ZIP.")
        if source.read("manifest.json") != PINNED_MANIFEST.read_bytes():
            raise ValueError("Bundle manifest does not match the pinned study.")
        if release_archive:
            read_frozen(release_archive, target, [case for case in cases if case["variables"] not in GENERATED])
        for case in provided:
            for name, expected_sha in paths(case).items():
                if name.endswith("/data.csv"):
                    continue
                path = target.joinpath(*portable_parts(name))
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.open(name) as reader, path.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
                check(path, expected_sha)
            write_csv(target / case["path"], case)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    generate = actions.add_parser("replay", help="Regenerate n150 and n250 in the pinned scientific environments.")
    for arg in ("classical", "core-python", "pag-python"):
        generate.add_argument("--" + arg, type=Path, required=True)
    generate.add_argument("--generator-file", type=Path)
    combine = actions.add_parser("build", help="Stage four frozen cases and the two supplemental cases.")
    combine.add_argument("--release-archive", type=Path, required=True)
    combine.add_argument("--supplement", type=Path, required=True)
    pack = actions.add_parser("bundle", help="Create a portable data bundle that omits duplicate CSV representations.")
    pack.add_argument("--inputs", type=Path, required=True)
    pack.add_argument("--supplement-only", action="store_true", help="Include only n150/n250 for a worker with the frozen archive.")
    unpack = actions.add_parser("install", help="Install an offline bundle, reproducing and checking every CSV twin.")
    unpack.add_argument("--bundle", type=Path, required=True)
    unpack.add_argument("--release-archive", type=Path, help="Pinned six-mixed-case release for a supplement-only bundle.")
    for cmd in (generate, combine, pack, unpack):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.classical, args.core_python, args.pag_python, args.output, args.generator_file)
    elif args.action == "build":
        build(args.release_archive, args.supplement, args.output)
    elif args.action == "bundle":
        bundle(args.inputs, args.output, args.supplement_only)
    else:
        install(args.bundle, args.output, args.release_archive)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
