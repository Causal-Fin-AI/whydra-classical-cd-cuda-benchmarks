"""Audit timing continuity, with only the Python standard library. Read-only.

Input is a captured ZIP or the matched study directory containing cold/, warm/,
and gpu-isolation/. A pending trial is never eligible for publication.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import zipfile


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit(read, files, include_pending=False):
    certs = {}
    canonical = {}
    for path in files:
        parts = path.split('/')
        if len(parts) != 5 or parts[0] not in ('cold','warm'):
            continue
        mode,phase,a,b,file = parts
        if phase in ('results','retries') and a=='settings':
            key = '/'.join((mode,phase,b))
            marker='record.json'
        elif phase=='skeleton':
            key='/'.join((mode,phase,a,b))
            marker='comparison.json'
        else:
            continue
        if file==marker:
            canonical[key]=path
        elif file=='gpu-isolation.json':
            certs[key]=path
    states=defaultdict(list)
    for b in read('gpu-isolation/ledger.jsonl').splitlines():
        event=json.loads(b)
        states[event['key'],event['trial']].append(event)
    result=[]
    for key in sorted(canonical):
        trial=None
        try:
            cert=json.loads(read(certs[key]))
            trial=cert['trial']
            trace=f'checks/{key}/{trial}/samples.jsonl'
            require(cert['key']==key and cert['trace']==trace,'Mismatched certificate or trace path')
            ledger=states[key,trial]
            require([e['state'] for e in ledger]==['waiting_for_idle','admitted_to_run','accepted_measurement'],
                    'Incomplete or conflicting isolation ledger')
            require(all(e['samples']==trace for e in ledger),'Mismatched ledger trace')
            rows=[json.loads(line) for line in read('gpu-isolation/'+trace).splitlines()]
            pre=[r for r in rows if r['phase']=='pre']
            workers=[r for r in rows if r['phase']=='worker']
            post=[r for r in rows if r['phase']=='post']
            require(len(pre)>=10 and workers and len(post)==3 and rows==pre+workers+post,'Incomplete pre/worker/post trace')
            # Earlier waiting-for-idle periods precede the qualifying admission window.
            span=[*pre[-10:],*workers,*post]
            require(all(math.isfinite(r['utc']) for r in span),'Non-finite heartbeat time')
            require(all(0 <= b['utc']-a['utc'] <= 6.0 for a,b in zip(span,span[1:])),
                    'Observer gap over 6 seconds or reversed UTC clock')
            stamps=('sample_started_utc','sample_started_monotonic','sample_ended_utc','sample_ended_monotonic')
            if any(k in r for r in span for k in stamps):
                require(all(all(k in r and math.isfinite(r[k]) for k in stamps) for r in span),
                        'Missing v2 acquisition clocks')
                for a,b in zip(span,span[1:]):
                    wall=b[stamps[0]]-a[stamps[0]]
                    steady=b[stamps[1]]-a[stamps[1]]
                    require(0<=wall<=6 and 0<=steady<=6 and abs(wall-steady)<=1, 'Sensor wall and monotonic gap')
                for r in span:
                    wall=r[stamps[2]]-r[stamps[0]]
                    steady=r[stamps[3]]-r[stamps[1]]
                    require(0<=wall<=2.25 and 0<=steady<=2.25 and abs(wall-steady)<=1, 'Sensor acquisition exceeded bounds')
            require(pre[-1]['utc']<=ledger[1]['utc']<=workers[0]['utc'] and post[-1]['utc']<=ledger[-1]['utc'],
                    'Heartbeat intervals do not cover the ledger')
            folder=canonical[key].rsplit('/',1)[0]
            p=json.loads(read(folder+'/process.json'))
            require(pre[-1]['utc']-0.1<=p['create_time']<=workers[0]['utc']+0.1,
                    'Missing preflight or first heartbeat at process launch')
            if canonical[key].endswith('/record.json'):
                r=json.loads(read(canonical[key]))['result']
                require(-0.15<=post[0]['utc']-p['create_time']-r['wall_seconds']<=6.0,
                        'Observed worker wall duration is not consistent with postflight')
                if 'attempt_fit_seconds' in r:
                    elapsed=r['attempt_fit_seconds']
                    measured=r['fit_ended_at_unix']-r['fit_started_at_unix']
                    require(elapsed>0 and abs(measured-elapsed)<=1 and measured>=0 and
                            p['create_time']<=r['fit_started_at_unix']<=r['fit_ended_at_unix']<=post[0]['utc'],
                            'Measured fit interval is outside observed process lifetime or clocks disagree')
                    require(r['details']['fit_end_perf_counter']-r['details']['fit_start_perf_counter']==elapsed,
                            'Recorded monotonic fit interval differs from fit clock')
            result.append(dict(key=key,trial=trial,ok=True))
        except (KeyError,ValueError,OSError) as exc:
            result.append(dict(key=key,trial=trial,ok=False,reason=str(exc)))
    if include_pending:
        for (key,trial), ledger in sorted(states.items()):
            if ledger[-1]['state'] in {'waiting_for_idle','admitted_to_run'}:
                result.append(dict(key=key,trial=trial,ok=False,reason='Pending trial has no final postflight and accepted ledger'))
    return result


def check(source, include_pending):
    if source.is_dir():
        # Only the small metadata files needed for this audit are read.
        files=(p.relative_to(source).as_posix() for mode in ('cold','warm') for p in (source/mode).rglob('*.json'))
        return audit(lambda name:(source/name).read_bytes(), files, include_pending)
    with zipfile.ZipFile(source) as z:
        prefix=json.loads(z.read('snapshot.json'))['path'].rstrip('/')+'/'
        return audit(lambda name:z.read(prefix+name), (p[len(prefix):] for p in z.namelist() if p.startswith(prefix)), include_pending)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--include-pending',action='store_true')
    args=parser.parse_args()
    report=check(args.source,args.include_pending)
    text=json.dumps(report,indent=2)
    if args.output:
        args.output.write_text(text+'\n',encoding='utf-8')
    else:
        print(text)
