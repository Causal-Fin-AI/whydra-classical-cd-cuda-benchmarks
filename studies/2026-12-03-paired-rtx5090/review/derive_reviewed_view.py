"""Compose a reviewed six-size archive from a frozen primary capture and optional supplement.

The only allowed exclusion is the original cold 500-node PC-skeleton repeat 1.
An optional later Eighonet capture can supply a newly measured eligible pair.
Python 3.11+ and the independent review checks next to this file are required.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

from check_continuity import check as continuity
from check_isolation import verify as isolation


SOURCE_SHA='6448592f223661764472086ec510579f9ea9d362e5e61ff672c212bb871551c4'
KEY='cold/skeleton/scaling_mixed_n500_seed0/repeat-1'
TRIAL='1796306679778988000'
REASON='19.266802-second worker-to-worker GPU telemetry gap exceeds the six-second continuity limit.'
FOLDER=KEY+'/'
CASE='scaling_mixed_n500_seed0'
LEDGER='gpu-isolation/ledger.jsonl'
PAPER_SHA='8f9245025e4a1e25494d928ad09ab7671289d6bcb29bd45af689b12135b24c62'
ANCHOR='664aeb851771527b8648d37ef6efd7fd25cc44f2b2b00d5a23a4359be6700953'
RAI_PREFIX='whydra-cuda-rai-scaling_mixed_n250_seed0-r'
PAIR_FILES={'comparison.json','cupc.json','cupc.log','gpu-isolation.json','process.json','whydra.json','whydra.log'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def packed(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def contents(path, expected):
    require(len(expected)==64 and sha(path.read_bytes())==expected, 'Archive SHA-256 mismatch')
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        data={n:z.read(n) for n in names}
        sums=json.loads(data['SHA256SUMS.json'])
        require(len(names)==len(data) and set(names)==set(sums)|{'snapshot.json','SHA256SUMS.json'}, 'Unexpected ZIP inventory')
        require(all(sha(data[n])==h for n,h in sums.items()),'Source member checksum mismatch')
        return data,json.loads(data['snapshot.json'])['path']+'/'

def validate_primary(data, prefix):
    baseline={}
    original_sums=json.loads(data['SHA256SUMS.json'])
    full=0
    for path,digest in original_sums.items():
        if not path.startswith(prefix):
            continue
        rel=path[len(prefix):]
        p=rel.split('/')
        if len(p)<5 or p[0] not in ('cold','warm'):
            continue
        if p[1]=='skeleton' or (p[1:3]==['results','settings'] and not p[3].startswith(RAI_PREFIX)):
            baseline[rel]=digest
        if len(p)==5 and p[1] in ('results','retries') and p[2]=='settings' and p[4]=='record.json':
            full+=1
            if p[1]=='retries':
                require(p[3].startswith(RAI_PREFIX),'An unexpected ordinary-fit retry was added')
    require(len(baseline)==2950 and sha(json.dumps(baseline,sort_keys=True,separators=(',',':')).encode())==ANCHOR,
            'The 290 published ordinary fits or 60 original skeleton receipts changed')
    require(290<=full<=310,'Unexpected full-graph attempt count')
    snap=json.loads(data['snapshot.json'])
    status=json.loads(data[prefix+'queue-status.json'])
    require(snap['stage'] in {'checkpoint','final'} and not snap.get('reviewed_view') and
            snap['files']==len(original_sums) and status['dataset_manifest_sha256']==PAPER_SHA,
            'Expected an original complete inventory from the clean six-size study')
    require(snap['stage']!='final' or status['state']=='finished','Final primary archive has an unfinished coordinator')
    check_rai(data,prefix,snap['stage']=='final')
    return full

def check_rai(data, prefix, final):
    for mode in ('cold','warm'):
        initial_statuses={}
        for phase,metrics,limit in [('results','metrics',1800),('retries','retry-metrics',10800)]:
            path=prefix+mode+'/'+phase+'/'
            manifest=path+'manifest.json'
            if manifest not in data:
                require(phase=='retries' and not final,'Missing primary phase manifest')
                continue
            plan=json.loads(data[manifest])
            require(plan['identity']['dataset_manifest_sha256']==PAPER_SHA,'RAI dataset manifest mismatch')
            tasks={t['id']:t for t in plan['tasks'] if t['id'].startswith(RAI_PREFIX)}
            require(set(tasks)=={RAI_PREFIX+str(seed) for seed in range(5)},'Unexpected RAI-250 slots')
            policies=json.loads(data.get(path+'policy.json',b'{}'))
            for seed in range(5):
                tid=RAI_PREFIX+str(seed); task=tasks[tid]
                require(task['algorithm']=='RAI' and task['library']=='whydra-cuda' and task['dataset_id']=='scaling_mixed_n250_seed0'
                        and task['seed']==seed and task['timing_mode']==mode and task['limits']['timeout_seconds']==limit,
                        'RAI-250 plan/limit/seed mismatch')
                name=path+'settings/'+tid+'/record.json'
                if name in data:
                    rec=json.loads(data[name]); r=rec['result']
                    require(task==rec['task'] and tid not in policies, 'RAI record conflicts with its plan or skip policy')
                    if phase=='results':
                        initial_statuses[seed]=r['status']
                    else:
                        require('timeout' in initial_statuses.values(),'Measured retry without measured initial timeout')
                    if r['status']=='timeout':
                        require(limit-1<=r['wall_seconds']<=limit+45 and r['total_seconds']>=r['wall_seconds']
                                and r.get('fit_seconds') is None and r.get('attempt_fit_seconds') is None,
                                'Measured timeout does not match the elapsed worker cap')
                        require('deadline' in r.get('error','').lower(),'Timeout lacks deadline evidence')
                elif tid in policies and policies[tid]['status']=='skipped_after_repeat_zero_timeout':
                    require(seed!=0 and policies[tid]['source']==RAI_PREFIX+'0','Skip lacks matching seed-zero source')
                    first=path+'settings/'+RAI_PREFIX+'0/record.json'
                    inferred=policies.get(RAI_PREFIX+'0',{}).get('status')=='timeout_inferred'
                    require((first in data and json.loads(data[first])['result']['status']=='timeout') or inferred,'No measured/inferred timeout for skip')
                elif final:
                    require(phase=='retries' and tid in policies and policies[tid]['status']=='initial_limit_not_reached'
                            and 'timeout' not in initial_statuses.values(),'Missing final measured RAI outcome/timeout policy')
            first=path+'settings/'+RAI_PREFIX+'0/record.json'
            if first in data and json.loads(data[first])['result']['status']=='timeout':
                require(not any(path+'settings/'+RAI_PREFIX+str(s)+'/record.json' in data for s in range(1,5)),
                        'Additional repeats were measured after seed-zero timeout')
            if final:
                score=prefix+mode+'/'+metrics+'/metrics.json'
                require(score in data and len({r['id'] for r in json.loads(data[score])['attempts'] if r['current']})==150,
                        'Missing final primary phase scores')


def make_zip(path, files):
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name, b in sorted(files.items()):
            item=zipfile.ZipInfo(name,date_time=(2026,12,3,0,0,0))
            item.create_system=3
            item.external_attr=0o600<<16
            z.writestr(item,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)


def add_replacement(data, prefix, source, replacement_sha, previous):
    other,base=contents(source,replacement_sha)
    cert=json.loads(other[base+FOLDER+'gpu-isolation.json'])
    trial=cert['trial']
    require(cert['key']==KEY and str(trial).isdecimal() and int(trial)>int(TRIAL), 'Replacement certificate must identify a fresh trial of the same pair')
    pair=json.loads(other[base+FOLDER+'comparison.json'])
    for k in ('dataset','repeat_seed','data_sha256','timing_mode','timing_protocol','alpha','ci','scope','warmups','arm_order',
              'warmup_seed','warmup_dataset','warmup_data_sha256'):
        require(pair.get(k)==previous.get(k),f'Replacement comparability mismatch: {k}')
    require(set(pair['records'])=={'whydra','cupc'} and all(v['status']=='ok' for v in pair['records'].values()),'Incomplete replacement pair')
    for lib,new in pair['records'].items():
        old=previous['records'][lib]
        arm=json.loads(other[base+FOLDER+lib+'.json'])
        require(arm=={k:value for k,value in new.items() if k!='metrics'},'Paired score does not match the underlying arm receipt')
        details=new['details']
        require(details['fit_end_perf_counter']-details['fit_start_perf_counter']==new['seconds']
                ==details['attempt_fit_seconds']==details['fit_seconds'] and new['seconds']>0,
                'Replacement elapsed timing disagrees with arm clocks')
        require(old['nodes']==new['nodes'],'Replacement node order mismatch')
        for k in ('gpu_name','cupc_binary_sha256','cuda_runtime_version','timing_mode','fit_scope','measured_seed','cuda_module_loading',
                  'timing_protocol','conditioning_cap','cuda_device','warmup_completed','whydra_cubins_preloaded','cupc_dll_loaded'):
            require(new['details'][k]==old['details'][k],f'Replacement {lib} mismatch: {k}')
    src='cold/results/manifest.json'
    host=json.loads(other[base+'replacement-host.json'])
    require(host['logical_cpu']==2 and host['cpu_affinity']==[2] and host['dataset_manifest_sha256']==PAPER_SHA,
            'Replacement host-CPU affinity or input manifest differs')
    require(json.loads(data[prefix+src])['identity']['hardware']==host['hardware'],
            'Replacement host/GPU identity differs')
    require(data[prefix+'gpu-isolation/protocol.json']==other[base+'gpu-isolation/protocol.json'],'Replacement GPU policy mismatch')
    def script_sha(files, suffix):
        hits=[sha(b) for name,b in files.items() if name.endswith(suffix)]
        require(len(hits)==1,'Expected one timing implementation '+suffix)
        return hits[0]
    for script in ('/baseline_impl/compare_skeleton.py','/runner_impl/skeletons.py','/runner_impl/gpu_isolation.py'):
        require(script_sha(data,script)==script_sha(other,script),'Replacement timing code changed: '+script)
    states=[]; lines=[]
    for line in other[base+LEDGER].splitlines():
        row=json.loads(line)
        if (row['key'],row['trial'])==(KEY,trial):
            states.append(row['state']); lines.append(line)
    require(states==['waiting_for_idle','admitted_to_run','accepted_measurement'],'Missing original replacement ledger proof')
    trace='gpu-isolation/'+cert['trace']
    require(trace=='gpu-isolation/checks/'+KEY+'/'+trial+'/samples.jsonl','Unexpected replacement trace path')
    require(prefix+trace not in data,'Duplicate replacement trace')
    data[prefix+trace]=other[base+trace]
    payload={k[len(base+FOLDER):]:b for k,b in other.items() if k.startswith(base+FOLDER)}
    require(payload.keys()==PAIR_FILES,'Unexpected target pair file inventory')
    for filename,b in payload.items():
        data[prefix+FOLDER+filename]=b
    data[prefix+LEDGER]+=b'\n'.join(lines)+b'\n'
    data[prefix+'checkpoint-review/replacement-snapshot.json']=other['snapshot.json']
    data[prefix+'checkpoint-review/replacement-SHA256SUMS.json']=other['SHA256SUMS.json']
    data[prefix+'checkpoint-review/replacement-host.json']=other[base+'replacement-host.json']
    return trial


def derive(source, out, replacement=None, replacement_sha=None, source_sha=SOURCE_SHA):
    require(source.resolve()!=out.resolve() and not out.exists(),'Output must be a new archive')
    data,prefix=contents(source,source_sha)
    original_snapshot=json.loads(data['snapshot.json'])
    full_count=validate_primary(data,prefix)
    primary_runs={name:sha(content) for name,content in data.items()
                  if any(name.startswith(prefix+mode+'/'+folder+'/') for mode in ('cold','warm')
                         for folder in ('results','retries','metrics','retry-metrics'))}
    bad=[x for x in continuity(source,False) if not x['ok']]
    require([(r['key'],r['trial']) for r in bad]==[(KEY,TRIAL)],'The known exclusion must be the sole failed source trial')
    cert=json.loads(data[prefix+FOLDER+'gpu-isolation.json'])
    require((cert['key'],cert['trial'])==(KEY,TRIAL),'Nonmatching original pair certificate')
    previous=json.loads(data[prefix+FOLDER+'comparison.json'])
    local=prefix+'checkpoint-review/'
    data[local+'source-snapshot.json']=data.pop('snapshot.json')
    data[local+'source-SHA256SUMS.json']=data.pop('SHA256SUMS.json')
    data[local+'source-ledger.jsonl']=data[prefix+LEDGER]
    quarantine='checkpoint-review/excluded/'+KEY+'/'+TRIAL+'/'
    original_names=[n for n in data if n.startswith(prefix+FOLDER)]
    require(len(original_names)>1,'No original pair payload')
    for n in original_names:
        data[prefix+quarantine+n[len(prefix+FOLDER):]]=data.pop(n)
    excluded=dict(state='excluded',origin='offline_independent_continuity_review',key=KEY,trial=TRIAL,
                  samples=cert['trace'],evidence=quarantine.rstrip('/'),reason=REASON,
                  source_archive_sha256=source_sha,source_checkpoint_utc=original_snapshot['captured_at'])
    data[prefix+LEDGER]=data[prefix+LEDGER].rstrip(b'\n')+b'\n'+json.dumps(excluded,separators=(',',':')).encode()+b'\n'
    review=dict(source_archive_sha256=source_sha,source_checkpoint_utc=original_snapshot['captured_at'],
                scope='Offline eligibility view; the original capture and original Eighonet ledger are preserved.',
                rule='No adjacent telemetry gap above six seconds across the admitted preflight, worker and postflight.',
                disposition=excluded, originals={n:prefix+quarantine+n[len(prefix+FOLDER):] for n in original_names},
                eligible_full_graph_fits=full_count, eligible_skeleton_pairs=59)
    if replacement:
        require(replacement_sha,'Supply the independently recorded replacement archive checksum')
        trial=add_replacement(data,prefix,replacement,replacement_sha,previous)
        review.update(replacement_trial=trial,replacement_archive_sha256=replacement_sha,eligible_skeleton_pairs=60)
    data[local+'review.json']=packed(review)
    stage=original_snapshot['stage'] if replacement else 'checkpoint'
    data['snapshot.json']=packed(dict(original_snapshot,stage=stage,files=len(data),reviewed_view=True,source_archive_sha256=source_sha))
    require(all(sha(data[name])==digest for name,digest in primary_runs.items()),'Primary graph results or metrics were changed')
    data['SHA256SUMS.json']=packed({n:sha(b) for n,b in data.items() if n!='snapshot.json'})
    with tempfile.TemporaryDirectory(dir=out.resolve().parent) as tmp:
        staging=Path(tmp)/'view.zip'
        make_zip(staging,data)
        isolation(staging)
        checks=continuity(staging,False)
        require(len(checks)==full_count+review['eligible_skeleton_pairs'] and all(row['ok'] for row in checks),
                'Composite view has invalid or missing continuity proofs')
        staging.rename(out)
    print(json.dumps(dict(output=str(out),bytes=out.stat().st_size,sha256=sha(out.read_bytes()),
                          eligible_full_graph_fits=full_count,eligible_skeleton_pairs=review['eligible_skeleton_pairs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--replacement',type=Path)
    p.add_argument('--replacement-sha256')
    p.add_argument('--base-sha256',default=SOURCE_SHA,help='Independently observed checksum of the primary checkpoint/final capture')
    a=p.parse_args()
    derive(a.source,a.output,a.replacement,a.replacement_sha256,a.base_sha256)
