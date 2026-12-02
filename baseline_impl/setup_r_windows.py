"""Prepare official Windows R binaries in the benchmark work area, with the classical version pins."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile


INSTALLER = 'https://cran.r-project.org/bin/windows/base/old/4.5.2/R-4.5.2-win.exe'
INSTALLER_MD5 = 'bc35c78e0a6c9790d7d540b44089f31f'
CRAN = 'https://cran.r-project.org/bin/windows/contrib/4.5'
BIOC = 'https://bioconductor.posit.co/packages/3.22/bioc/bin/windows/contrib/4.5'
SNAPSHOT = 'https://packagemanager.posit.co/cran/2026-11-15/bin/windows/contrib/4.5'


def fetch(url, path):
    temp = path.with_suffix(path.suffix + '.part')
    with urllib.request.urlopen(url, timeout=120) as response, temp.open('wb') as out:
        shutil.copyfileobj(response, out)
    temp.replace(path)


def get_package(pin, cache):
    name, version = pin['name'], pin['version']
    archive = cache / f'{name}_{version}.zip'
    roots = [BIOC] if 'bioconductor' in pin['url'] else [CRAN, SNAPSHOT]
    for root in roots:
        url = f'{root}/{archive.name}'
        if not archive.exists():
            try:
                fetch(url, archive)
            except urllib.error.HTTPError as error:
                if error.code not in (403, 404) or root == roots[-1]:
                    raise
                continue
        with zipfile.ZipFile(archive) as z:
            description = z.read(name + '/DESCRIPTION').decode('utf-8', errors='replace').splitlines()
            if 'Package: ' + name not in description or 'Version: ' + version not in description:
                raise ValueError(f'Unexpected package in {archive}')
            for member in z.namelist():
                path = Path(member)
                if path.is_absolute() or '..' in path.parts or path.parts[0] != name:
                    raise ValueError(f'Unexpected path in {archive}: {member}')
        return {'name': name, 'version': version, 'archive': str(archive),
                'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}
    raise RuntimeError(f'Cannot fetch {archive.name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='New isolated R working directory')
    parser.add_argument('--lock', type=Path, required=True, help='classical/benchmarking/synthetic/env/r-sources.json')
    parser.add_argument('--stage-only', action='store_true', help='Download and validate without running Windows code')
    args = parser.parse_args()
    root = args.root.resolve()
    r_home, lib, cache = root/'R-4.5.2', root/'library', root/'downloads'
    cache.mkdir(parents=True, exist_ok=True)
    installer = cache / 'R-4.5.2-win.exe'
    if not installer.exists():
        fetch(INSTALLER, installer)
    if hashlib.md5(installer.read_bytes()).hexdigest() != INSTALLER_MD5:
        raise ValueError('The R installer differs from the CRAN-published checksum')
    pins = json.loads(args.lock.read_text())['packages']
    with ThreadPoolExecutor(max_workers=5) as pool:
        archives = list(pool.map(lambda p: get_package(p, cache), pins))
    (root/'windows-binaries.json').write_text(json.dumps(archives, indent=2))
    if args.stage_only:
        return
    if os.name != 'nt':
        parser.error('Installing R requires Windows; use --stage-only elsewhere')
    executable = r_home/'bin/Rscript.exe'
    if not executable.exists():
        subprocess.run([str(installer), '/CURRENTUSER', '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART',
                        '/NOICONS', '/TASKS=', f'/DIR={r_home}'], check=True, timeout=600)
    lib.mkdir(parents=True, exist_ok=True)
    for package in archives:
        target = lib / package['name']
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=root) as staging, zipfile.ZipFile(package['archive']) as z:
                z.extractall(staging)
                (Path(staging)/package['name']).replace(target)
    env = dict(os.environ, R_LIBS_USER=str(lib), R_HOME=str(r_home))
    code = ('stopifnot(as.character(getRversion()) == "4.5.2");library(pcalg);library(bnlearn);library(jsonlite);'
            'x=fromJSON(commandArgs(TRUE)[1]);stopifnot(all(vapply(seq_len(nrow(x)), function(i) '
            'as.character(packageVersion(x$name[i])) == as.character(package_version(x$version[i])), logical(1))));'
            'print(.libPaths());print(sessionInfo())')
    proc = subprocess.run([str(executable), '--vanilla', '-e', code, str(root/'windows-binaries.json')],
                          env=env, text=True, capture_output=True)
    (root/'validation.log').write_text(proc.stdout + proc.stderr, encoding='utf-8')
    proc.check_returncode()
    print(json.dumps({'Rscript': str(executable), 'R_HOME': str(r_home), 'R_LIBS_USER': str(lib)}), flush=True)


if __name__ == '__main__':
    main()
