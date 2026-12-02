"""Start or resume the six-size mixed-graph paper benchmark on a prepared worker."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'runner_impl'))
sys.path.insert(0, str(HERE / 'setup'))
from portable import executable, locked, read
from run_size_sweep import study_environment
from stage_paper_inputs import MANIFEST_SHA


def process_identity(pid):
    return {'pid': pid, 'create_time': psutil.Process(pid).create_time()}


def still_running(identity):
    if not identity or not {'pid', 'create_time'} <= identity.keys():
        return False
    try:
        process = psutil.Process(identity['pid'])
        return abs(process.create_time() - identity['create_time']) < 0.001 and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class BenchmarkBusy(RuntimeError):
    """An active benchmark owns this worker or its device lock."""


def check_previous_jobs(root, output):
    old = root / 'queue-status.json'
    if old.is_file():
        record = read(old)
        pid = record.get('pid')
        if pid and record.get('phase') not in {'finished', 'stopped', 'partial'}:
            try:
                process = psutil.Process(pid)
                candidates = [Path(arg) for arg in process.cmdline() if Path(arg).name.lower() in {'run_study.py', 'queue_study.py'}]
                if any((Path(process.cwd()) / script).resolve().parent == root for script in candidates):
                    raise BenchmarkBusy(f'The layered study is still running (PID {pid}, phase {record.get("phase")}).')
            except psutil.NoSuchProcess:
                pass
    # A worker may survive an interrupted notebook or coordinator. PID plus
    # creation time distinguishes that worker from an unrelated recycled PID.
    for directory in (root / 'results', output / 'results', output / 'retries'):
        for path in directory.glob('settings/*/process.json'):
            identity = read(path)
            if still_running(identity):
                raise BenchmarkBusy(f'A benchmark worker is still running (PID {identity["pid"]}, {path.parent.name}).')


@contextmanager
def exclusive(path):
    with ExitStack() as stack:
        try:
            stack.enter_context(locked(path))
        except OSError as exc:
            raise BenchmarkBusy(f'Another benchmark holds {path}') from exc
        yield


@contextmanager
def wait_for_worker(root, out, wait, enqueue):
    """Keep the layered queue lock once the prior study and its workers release it."""
    previous_blocker = None
    if wait:
        enqueue('Checking the layered queue and physical-device locks')
    while True:
        with ExitStack() as stack:
            try:
                stack.enter_context(exclusive(root / 'results/queue.lock'))
                check_previous_jobs(root, out)
                with exclusive(root / 'results/launcher.lock'):
                    pass
            except BenchmarkBusy as error:
                if not wait:
                    raise
                blocker = str(error)
            else:
                yield
                return
        if blocker != previous_blocker:
            enqueue(blocker)
            previous_blocker = blocker
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE)
    parser.add_argument('--data', type=Path, help='Default: ROOT/mixed-paper-inputs')
    parser.add_argument('--output', type=Path, help='Default: ROOT/paper-sweep')
    parser.add_argument('--wait-for-layered', action='store_true',
                        help='Queue this study until the existing layered run and its workers finish')
    parser.add_argument('--whydra-only', action='store_true', help='Run and score Whydra initial and eligible retry fits only')
    args = parser.parse_args()
    root = args.root.resolve()
    data = (args.data or root / 'mixed-paper-inputs').resolve()
    out = (args.output or root / 'paper-sweep').resolve()
    if out == root or out.is_relative_to(root / 'results') or out.is_relative_to(root / 'metrics') or out.is_relative_to(data):
        parser.error('Choose an output directory separate from the layered study and the frozen input data')
    if hashlib.sha256((data / 'manifest.json').read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError(f'Expected the six-size paper manifest {MANIFEST_SHA} at {data}')
    cfg = root / 'interpreters.json'
    coordinator = executable(root, read(cfg), 'whydra-cuda')
    if not coordinator or not coordinator.is_file():
        raise FileNotFoundError(f'Configure the Whydra CUDA interpreter in {cfg}')
    status_path = out / 'queue-status.json'
    runtime = study_environment(root)
    common = ['--root', str(root), '--data', str(data), '--output', str(out), '--manifest-sha256', MANIFEST_SHA]
    sweep = [str(coordinator), '-u', str(root / 'run_size_sweep.py'), *common]
    mode = 'whydra-only' if args.whydra_only else 'all'
    identity = process_identity(os.getpid())

    def write(state, phase, **fields):
        record = dict(state=state, phase=phase, mode=mode, coordinator=identity, updated_at_unix=time.time(),
                      dataset_manifest_sha256=MANIFEST_SHA, data=str(data), output=str(out), **fields)
        temp = status_path.with_suffix('.tmp')
        temp.write_text(json.dumps(record, indent=2), encoding='utf-8')
        temp.replace(status_path)
        print(f'{time.asctime()} {state}: {phase}', flush=True)

    def step(phase, command):
        write('starting', phase)
        child = subprocess.Popen(command, cwd=root, env=runtime)
        try:
            child_identity = process_identity(child.pid)
        except psutil.NoSuchProcess:
            child_identity = None  # The child exited between Popen and the status write.
        write('running', phase, child=child_identity)
        try:
            rc = child.wait()
        except BaseException as error:
            # Keep the child identity so a second launcher will not overlap it.
            write('interrupted', phase, child=child_identity, error=repr(error))
            raise
        if rc:
            write('failed', phase, returncode=rc)
            raise subprocess.CalledProcessError(rc, command)

    # The existing layered coordinator holds results/queue.lock across its
    # phases. Each child separately acquires the common launcher (device) lock.
    with ExitStack() as locks:
        locks.enter_context(exclusive(root / '.paper-coordinator.lock'))
        locks.enter_context(exclusive(out / 'paper.lock'))
        previous = read(status_path) if status_path.is_file() else {}
        if still_running(previous.get('child')):
            raise RuntimeError(f'An earlier paper phase still has a live child: {previous["child"]}')
        with exclusive(out / 'queue.lock'):
            pass  # Refuse a standalone paper CLI using this output.
        def enqueue(reason):
            write('queued', 'Waiting for the layered benchmark', blocker=reason)
        locks.enter_context(wait_for_worker(root, out, args.wait_for_layered, enqueue))
        step('Whydra initial fits', [*sweep, '--phase', 'initial', '--libraries', 'whydra-cuda', '--no-score'])
        if not args.whydra_only:
            step('Paired PC skeletons', [str(coordinator), '-u', str(root / 'runner_impl/skeletons.py'),
                 *common, '--repeat-seeds', '0', '1', '2', '3', '4'])
        step('Score initial Whydra fits', [*sweep, '--phase', 'initial', '--score-only'])
        if not args.whydra_only:
            # The installer publishes this key atomically after package setup.
            andrey = executable(root, read(cfg), 'andrey-cuda')
            if not andrey or not andrey.is_file():
                write('waiting', 'Andrey CUDA interpreter', configuration=str(cfg),
                      setup='python setup/prepare_windows.py --root . --only andrey-cuda')
            while not andrey or not andrey.is_file():
                time.sleep(20)
                andrey = executable(root, read(cfg), 'andrey-cuda')
            step('Andrey initial fits', [*sweep, '--phase', 'initial', '--libraries', 'andrey-cuda', '--no-score'])
            step('Score initial fits for both libraries', [*sweep, '--phase', 'initial', '--score-only'])
        libraries = ['whydra-cuda'] if args.whydra_only else ['whydra-cuda', 'andrey-cuda']
        step('Eligible three-hour retries', [*sweep, '--phase', 'retry', '--libraries', *libraries, '--no-score'])
        step('Score retries', [*sweep, '--phase', 'retry', '--score-only'])
        write('finished', 'Paper benchmark phases completed')


if __name__ == '__main__':
    main()
