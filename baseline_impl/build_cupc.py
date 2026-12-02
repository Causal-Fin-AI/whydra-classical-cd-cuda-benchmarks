"""Build the pinned cuPC-S solver for a single GPU and verify its C entry point."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent


def compiler_environment():
    env = os.environ.copy()
    if os.name != 'nt' or shutil.which('cl'):
        return env
    # nvcc invokes MSVC's compiler and linker and needs their INCLUDE/LIB paths.
    program_files = env.get('PROGRAMFILES(X86)') or env.get('ProgramFiles(x86)') or r'C:\Program Files (x86)'
    vswhere = Path(program_files) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    installation = subprocess.check_output(
        [str(vswhere), '-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
         '-property', 'installationPath'], text=True).strip()
    vcvars = Path(installation) / 'VC/Auxiliary/Build/vcvars64.bat'
    if not vcvars.is_file():
        raise RuntimeError('No x64 Visual Studio C++ build tools found')
    shell = env.get('COMSPEC', 'cmd.exe')
    command = f'"{shell}" /d /u /c call "{vcvars}" >nul && set'
    output = subprocess.check_output(command)
    for line in output.decode('utf-16le').splitlines():
        key, sep, value = line.partition('=')
        if key and sep:
            env[key.upper()] = value
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', default='sm_120')
    parser.add_argument('--nvcc', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / ('Skeleton.dll' if os.name == 'nt' else 'Skeleton.so'))
    args = parser.parse_args()
    env = compiler_environment()
    nvcc = args.nvcc or shutil.which('nvcc', path=env.get('PATH'))
    if not nvcc and env.get('CUDA_PATH'):
        nvcc = Path(env['CUDA_PATH']) / 'bin/nvcc.exe'
    if not nvcc:
        parser.error('CUDA compiler not found. Pass --nvcc <full path>.')
    env['PATH'] = str(Path(nvcc).resolve().parent) + os.pathsep + env.get('PATH', '')
    supported = subprocess.check_output([str(nvcc), '--list-gpu-code'], text=True, env=env).split()
    if args.arch not in supported:
        parser.error(f'{nvcc} does not list {args.arch}; select a toolkit that targets your GPU')
    output = args.output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    source = ROOT / 'cupc/cuPC-S.cu'
    args_build = [str(nvcc), '-O3', f'-arch={args.arch}', '--shared']
    if os.name == 'nt':
        args_build += ['-Xlinker', '/EXPORT:Skeleton', '--cudart', 'static']
    else:
        args_build += ['-Xcompiler', '-fPIC']
    args_build += ['-o', str(output), str(source)]
    subprocess.run(args_build, env=env, cwd=output.parent, check=True)
    getattr(ctypes.CDLL(str(output)), 'Skeleton')
    receipt = {'source': 'LIS-Laboratory/cupc@8ed927c72e45fc20cc9f3956dcfa2d6ffa200316',
               'command': args_build, 'arch': args.arch, 'nvcc': subprocess.check_output(
                   [str(nvcc), '--version'], env=env, text=True).strip(),
               'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'library_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix('.build.json').write_text(json.dumps(receipt, indent=2))
    print(output, flush=True)


if __name__ == '__main__':
    main()
