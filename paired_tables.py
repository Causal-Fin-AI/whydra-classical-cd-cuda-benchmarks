"""Render matched cold/warm CUDA results directly from their manifests and measured receipts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib

from runner_impl.matched_fit import PROTOCOL as FULL_PROTOCOL
from paper_tables import PHASES, TIMEOUT, Slot, choose_slots, finite, load, md_table, metric_value, number, read_phase, typical

SIZES = (10, 50, 100, 150, 250, 500)
MODES = ('cold', 'warm')
FULL = [('PC', 'andrey-cuda'), ('PC', 'whydra-cuda'), ('FCI', 'andrey-cuda'), ('FCI', 'whydra-cuda'), ('RAI', 'whydra-cuda')]
SKELETON = [('PC skeleton', 'cupc'), ('PC skeleton', 'whydra')]
LIBRARY = {'andrey-cuda': 'Andrey (hybrid)', 'whydra-cuda': 'Whydra CUDA', 'cupc': 'cuPC-S', 'whydra': 'Whydra CUDA'}
MANIFEST = Path(__file__).parent / 'setup/paper-input-manifest.json'
PAPER_SHA = '8f9245025e4a1e25494d928ad09ab7671289d6bcb29bd45af689b12135b24c62'
SKELETON_PROTOCOL = 'matched-pc-skeleton-v1'
REPO = 'https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks'
LOTUS = 'https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7257306550'


@dataclass
class Repeat:
    slot: Slot
    raw: dict
    limit: int

    @property
    def invalid(self):
        error = str(self.raw.get('error', '')).lower()
        return self.slot.status == 'invalid_graph' or (self.slot.status == 'failed' and
                 self.raw.get('stage') == 'measured_fit' and any(s in error for s in ('invalid cpdag', 'invalid pag', 'directed cycle')))


def timing(rows, pending):
    accepted = [r for r in rows if r.slot.accepted and finite(r.slot.fit)]
    measured = [r for r in rows if r.slot.measured or r.slot.status == 'timeout_inferred']
    if accepted:
        text = number(typical(r.slot.fit for r in accepted))
        if any(r.slot.audit == 'reject' for r in accepted):
            text += '†'
        if any(r.slot.audit == 'unknown' for r in accepted):
            text += '?'
        if len(accepted) < 5:
            text += f' ({len(accepted)}/5)'
    elif measured and all(r.invalid for r in measured):
        intervals = [r.raw['fit_seconds'] if finite(r.raw.get('fit_seconds')) else r.raw.get('attempt_fit_seconds') for r in measured]
        if all(finite(v) for v in intervals):
            text = number(typical(intervals)) + '<sup>++</sup>'
            if len(intervals) < 5:
                text += f' ({len(intervals)}/5)'
        else:
            text = 'Invalid (time unavailable)'
    elif measured and all(r.slot.status in TIMEOUT for r in measured):
        if all(r.slot.status == 'timeout_inferred' for r in measured):
            text = 'TMO (inferred)'
        else:
            limits = sorted({r.limit for r in measured if r.slot.status == 'timeout'})
            text = '/'.join(f'{v:,}' for v in limits) + ' (TMO)'
    else:
        text = '×' if measured else '—'
    return text + ('‡' if pending and text != '—' else '')


def summarize(values):
    selected = [v for v in values if finite(v)]
    return f'{number(typical(selected))} ({len(selected)})' if selected else '—'


def validate_timing(details, mode, warm_sha, where, protocol=FULL_PROTOCOL):
    if details.get('timing_mode') != mode or details.get('timing_protocol') != protocol:
        raise ValueError(f'Wrong timing mode or missing protocol in {where}')
    if details.get('warmups') != int(mode == 'warm') or (mode == 'warm' and
            (details.get('warmup_seed') != 0 or details.get('warmup_data_sha256') != warm_sha)):
        raise ValueError(f'Unexpected completed warmup count, seed or data in {where}')


def verify_final_scores(path, manifest, tasks, receipts):
    if not path.is_file():
        raise ValueError(f'Final report requires completed scoring: {path}')
    report = load(path)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    runs = [r['run'] for r in report['provenance']['runs'] if r['manifest_sha256'] == digest]
    if len(runs) != 1:
        raise ValueError(f'Final scores have the wrong manifest: {path}')
    current = {row['id']: row for row in report['attempts'] if row['current'] and row['run'] == runs[0]}
    if current.keys() != tasks.keys():
        raise ValueError(f'Final scores are missing planned slots: {path}')
    for tid, row in current.items():
        record = receipts.get(tid, {'status': 'not_run'})
        if (row['raw_status'] != record['status'] or row['graph_hash'] != record.get('graph_hash')
                or row.get('incomplete_record_evidence')):
            raise ValueError(f'Final scores disagree with the current record for {tid} in {path}')
        scored_fit = row.get('resources', {}).get('fit_seconds', {})
        if record.get('fit_seconds') != scored_fit.get('value') or (record.get('fit_seconds') is not None and scored_fit.get('status') != 'ok'):
            raise ValueError(f'Final scores have a stale fit time for {tid} in {path}')


def read_mode(study, mode, cases, require_scores=False):
    directory = study / mode
    warm_hash = cases[10]['files']['data.npy']
    tasks = {}
    phases, raw_by_phase, evidence = {}, {}, []
    hardware = None
    for phase, (folder, metric_folder) in PHASES.items():
        phase_tasks, slots, identity = read_phase(directory, phase)
        phases[phase] = slots
        raw_by_phase[phase] = {}
        if not phase_tasks:
            if require_scores:
                raise ValueError(f'Final report requires a populated manifest in {directory/folder}')
            continue
        if hardware and hardware != identity.get('hardware'):
            raise ValueError(f'Hardware changed between phases under {directory}')
        hardware = identity.get('hardware')
        if identity.get('dataset_manifest_sha256') != PAPER_SHA:
            raise ValueError(f'Unrecognized dataset manifest under {directory/folder}')
        expected = {(a, lib, n, seed) for a, lib in FULL for n in SIZES for seed in range(5)}
        unique = set()
        for tid, task in phase_tasks.items():
            n = len(task['nodes'])
            unique.add((task['algorithm'], task['library'], n, task['seed']))
            if (task.get('timing_mode') != mode or n not in cases or task['dataset_id'] != cases[n]['id']
                    or task['nodes'] != cases[n]['nodes'] or task['n_jobs'] != 1 or task['graph_seed'] != 0
                    or task.get('warmup_data_sha256') != warm_hash
                    or task['limits']['timeout_seconds'] != (1800 if phase == 'initial' else 10800)):
                raise ValueError(f'Unexpected timing mode, data, workers or warmup for {tid}')
            if tid in tasks and {k:v for k,v in tasks[tid].items() if k != 'limits'} != {k:v for k,v in task.items() if k != 'limits'}:
                raise ValueError(f'Initial and retry task disagree for {tid}')
            tasks[tid] = task
            path = directory / folder / 'settings' / tid / 'record.json'
            if path.exists():
                raw = load(path)['result']
                if 'fit_seconds' in raw or 'attempt_fit_seconds' in raw or slots[tid].accepted:
                    validate_timing(raw.get('details', {}), mode, warm_hash, path)
                raw_by_phase[phase][tid] = raw
            elif slots[tid].measured:
                raise ValueError(f'Missing original paired fit record: {path}')
            if slots[tid].measured and slots[tid].status not in TIMEOUT:
                evidence.append((task['algorithm'], task['library'], slots[tid]))
        if unique != expected or len(phase_tasks) != len(expected):
            raise ValueError(f'Unexpected grid in {directory/folder}')
        if require_scores:
            verify_final_scores(directory / metric_folder / 'metrics.json', directory / folder / 'manifest.json',
                                phase_tasks, raw_by_phase[phase])
    first, retry = phases['initial'], phases['retry']
    groups = defaultdict(list)
    for tid, task in tasks.items():
        groups[task['algorithm'], task['library'], len(task['nodes'])].append(tid)
    per_cell = {}
    for a, lib in FULL:
        for n in SIZES:
            ids = sorted(groups[a, lib, n]); results = []
            selected, pending = choose_slots(ids, first, retry)
            for tid, slot in zip(ids, selected):
                is_retry = tid in retry and slot is retry[tid]
                phase, limit = ('retry', 10800) if is_retry else ('initial', 1800)
                results.append(Repeat(slot, raw_by_phase[phase].get(tid, {}), limit))
            per_cell[a, lib, n] = (results, pending if ids else 5)
    paired = Counter()
    agreements = Counter()
    for n, case in cases.items():
        arms = defaultdict(list)
        for seed in range(5):
            path = directory / 'skeleton' / case['id'] / f'repeat-{seed}' / 'comparison.json'
            if not path.exists():
                continue
            pair = load(path)
            validate_timing(pair, mode, warm_hash, path, SKELETON_PROTOCOL)
            if (pair['timing_protocol'] != SKELETON_PROTOCOL or pair.get('data_sha256') != case['files']['data.npy']
                    or pair.get('repeat_seed') != seed or set(pair['records']) != {'cupc','whydra'}):
                raise ValueError(f'Wrong paired skeleton receipt in {path}')
            if pair.get('skeleton_symmetric_difference') is not None:
                paired[n] += 1
                agreements[n] += int(pair['skeleton_symmetric_difference'] == 0)
            for arm, raw in pair['records'].items():
                status = raw['status']
                accepted = status == 'ok'
                details = raw.get('details', {})
                if accepted or 'seconds' in raw:
                    validate_timing(details, mode, warm_hash, path, SKELETON_PROTOCOL)
                values = dict(raw, fit_seconds=raw.get('seconds'), attempt_fit_seconds=details.get('attempt_fit_seconds'))
                arms[arm].append(Repeat(Slot(status, accepted, raw.get('seconds'), 'skeleton'), values, 1800))
        for a, arm in SKELETON:
            per_cell[a, arm, n] = (arms[arm], 5 - len(arms[arm]))
    return per_cell, evidence, paired, agreements, hardware


def measurements(study, *, interim=False, release_url=None):
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != PAPER_SHA:
        raise ValueError('The checked-in mixed-input manifest differs from the paper release')
    cases = {c['variables']: c for c in load(MANIFEST)['cases']}
    qfile = study / 'queue-status.json'
    queue = load(qfile) if qfile.exists() else {}
    if not queue and not any((study/m/'results/manifest.json').exists() for m in MODES):
        raise ValueError('No matched coordinator status or measured-phase manifest found')
    if not interim and queue.get('state') != 'finished':
        raise ValueError('Final report requires the finished coordinator receipt. Use --interim for a checkpoint.')
    front, validity, memory, quality, skeleton_scores = [], [], [], [], []
    pending = {}
    cpu_ci = []
    hardware = None
    for mode in MODES:
        cells, evidence, paired, agreements, run_hardware = read_mode(study,mode,cases, require_scores=not interim)
        if hardware and run_hardware and hardware != run_hardware:
            raise ValueError('The cold and warm runs used different hardware')
        hardware = run_hardware or hardware
        pending[mode] = sum(count for _, count in cells.values())
        for algorithm, lib in FULL + SKELETON:
            front.append([algorithm, LIBRARY[lib], mode] + [timing(*cells[algorithm,lib,n]) for n in SIZES])
            if (algorithm,lib) in FULL:
                slots = [slot for a,l,slot in evidence if (a,l) == (algorithm,lib)]
                passed = sum(s.accepted and s.audit == 'pass' for s in slots)
                unknown = sum(s.accepted and s.audit == 'unknown' for s in slots)
                validity.append([algorithm, LIBRARY[lib], mode, f'{passed}/{len(slots)}' if slots else '—', unknown])
            for n in SIZES:
                reps = [r for r in cells[algorithm,lib,n][0] if r.slot.accepted]
                if not reps:
                    continue
                native_cpu_ci = sum(r.raw.get('details', {}).get('execution', {}).get('actual_backend') == 'cuda_initialized_cpu_ci'
                                    for r in reps)
                if native_cpu_ci:
                    cpu_ci.append(f'{algorithm}, {n} nodes, {mode} ({native_cpu_ci}/{len(reps)})')
                if (algorithm,lib) in SKELETON:
                    m = [summarize(r.raw.get('metrics',{}).get(k) for r in reps) for k in ('skeleton_f1','adjacency_shd')]
                    skeleton_scores.append([LIBRARY[lib], mode, n, *m, f'{agreements[n]}/{paired[n]}' if paired[n] else '—'])
                else:
                    m = []
                    for key in ('skeleton_f1', 'endpoint_shd', 'sid_whydra'):
                        reference = 'sid_reference' if key == 'sid_whydra' else 'reference'
                        data = [r.slot for r in reps if r.slot.audit == 'pass' and
                            (v := (r.slot.quality or {}).get('validation',{}).get(reference,{})).get('status') == 'ok' and v.get('value') is True]
                        m.append(summarize(metric_value(s,key) for s in data))
                    if any(value != '—' for value in m):
                        quality.append([algorithm,LIBRARY[lib],mode,n,*m])
                if n in (100,500):
                    rss = summarize(metric_value(r.slot,'peak_rss_mib',resource=True) for r in reps)
                    nvml = summarize(metric_value(r.slot,'peak_accelerator_mib',resource=True) for r in reps)
                    def allocator(key):
                        values = [r.raw.get('details',{}).get(key) for r in reps]
                        return summarize(v/2**20 for v in values if finite(v))
                    if (algorithm,lib) in SKELETON:
                        rss = allocator('process_lifetime_peak_rss_bytes')
                    torch_peak = allocator('torch_peak_allocated_bytes') if lib != 'cupc' else '—'
                    if any(x != '—' for x in (rss,nvml,torch_peak)):
                        memory.append([algorithm,LIBRARY[lib],mode,n,rss,nvml,torch_peak])
    if not interim and any(pending.values()):
        raise ValueError(f'Final report would omit planned measurements or retries: {pending}')
    # Keep both modes adjacent for direct comparison within each implementation.
    order = {(a, LIBRARY[lib]): i for i,(a,lib) in enumerate(FULL+SKELETON)}
    front.sort(key=lambda row:(order[row[0],row[1]],row[2]))
    def block(headers, rows, empty):
        return '\n'.join(md_table(headers,rows)) if rows else empty
    links = f'[Original Lotus CPU tables]({LOTUS}) · [Benchmark source]({REPO}) · [Frozen six-size inputs]({REPO}/releases/tag/mixed-paper-inputs-v1)'
    if release_url:
        links += f' · [Paired records and metrics]({release_url})'
    parts = ['## Matched CUDA fit times on the paper’s mixed graphs', links]
    if interim:
        suffix = ''
        if queue.get('updated_at_unix'):
            ts = datetime.fromtimestamp(queue['updated_at_unix'],timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
            suffix = f' The coordinator last reported {queue.get("phase", "its phase")} at {ts}.'
        parts.append('**Interim checkpoint.** ' + ', '.join(f'{m} has {p} outstanding slots' for m,p in pending.items()) +
                     ' across full fits, eligible retries and skeleton arms.' + suffix)
    parts.extend(['Median seconds on one Eighonet RTX 5090 and one host CPU worker. Each column gives the number of nodes. '
        'A **cold** measurement is the first fit in a fresh process after CUDA and native dependencies are ready. '
        'A **warm** measurement follows exactly one discarded fit of the same algorithm and implementation on the frozen 10-node input (seed 0). '
        'Target fits use seeds 0–4 on the same 10,000 observations for each size. Andrey uses GPU correlation and CPU Fisher–Z search.',
        block(['Algorithm / stage','Library','Mode',*SIZES],front,''),
        '**<sup>++</sup>** means every observed fit in the cell produced a rejected graph or raised an explicit invalid-graph error. '
        'The number is the median measured fit interval through return or exception. **†** marks a runner-accepted graph rejected by the independent audit. '
        '**?** means an audit is unresolved. **‡** marks an incomplete cell. A count such as (3/5) gives the repeats contributing to the median. '
        '**TMO** gives a measured timeout limit or an explicit policy inference. **×** means attempts yielded no usable timing for these categories. **—** means no measurement.',
        'Full fits measure the defensive input copy, model construction, search and synchronized native host endpoint matrix. PC skeleton rows stop at the synchronized host adjacency, '
        'before orientation. Both clocks exclude imports, file I/O, discarded warmup, benchmark-side graph validation and scoring. cuPC-S supports conditioning through order 14. '
        'The 1,800-second initial and 10,800-second retry limits are whole-worker deadlines, including preparation and any warmup. Eligible full fits can retry. The retry outcome supersedes the initial outcome for the same fit seed.'])
    if cpu_ci:
        parts.append('The following runner-accepted Whydra fits initialized CUDA and ran their conditional-independence tests on the CPU (' + ', '.join(cpu_ci) + ').')
    qtext = block(['Algorithm','Library','Mode','Nodes','Skeleton F1','Endpoint SHD','SIDWhydra'],quality,'No independently validated full-graph scores are available.')
    stex = block(['Library','Mode','Nodes','Skeleton F1','Adjacency SHD','Pairs with identical edges'],skeleton_scores,'No skeleton scores are available.')
    aud = block(['Algorithm','Library','Mode','Audit passes / measured non-timeout attempts','Awaiting audit'],validity,'No audit results are available.')
    mem = block(['Algorithm / stage','Library','Mode','Nodes','Process RSS','NVML GPU','PyTorch allocated'],memory,'No eligible memory measurements are available.')
    parts.extend(['<details>\n<summary>Structural validity, memory and graph quality</summary>',
        '### Independent structural validity\n\nCounts include measured, non-timeout full-graph attempts from both phases.\n\n'+aud,
        '### Peak memory at 100 and 500 nodes\n\nMedians in MiB across runner-accepted repeats. Parentheses give measurement counts. '
        'Full fits report sampled process-tree peak RSS over the worker lifetime, including startup and warmup. Skeletons report the OS process-lifetime peak working set through measured return. '
        'NVML reports process-attributable GPU samples when Windows exposes them. PyTorch shows allocator peaks reset after any warmup and includes live allocations at the start of the measured fit. '
        'Native cuPC buffers bypass PyTorch. Windows PSS is unavailable.\n\n'+mem,
        '### Graph quality\n\nFull-graph metrics require independently valid predictions and validated references. Skeleton scores use undirected adjacency. Parentheses give available counts.\n\n'+qtext+'\n\n'+stex,
        '</details>'])
    return '\n\n'.join(parts)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True, help='Matched coordinator directory with cold/ and warm/ subdirectories')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--interim','--checkpoint', action='store_true', help='Explicitly mark uncompleted measurements and audits')
    parser.add_argument('--release-url', help='Link to the archived receipts for this matched study')
    args=parser.parse_args()
    result=measurements(args.study,interim=args.interim,release_url=args.release_url)
    if args.output:
        args.output.write_text(result,encoding='utf-8')
    else:
        print(result,end='')


if __name__ == '__main__':
    main()
