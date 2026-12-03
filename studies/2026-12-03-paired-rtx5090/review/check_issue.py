"""Rebuild paired issue table cells from raw receipts and the scorer, without renderer imports."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile

from check_scores import ALGORITHMS, SIZES, validate
from check_continuity import check as continuity
from check_isolation import verify as isolation

LIBS = {'whydra-cuda': 'Whydra CUDA', 'andrey-cuda': 'Andrey (hybrid)', 'cupc': 'cuPC-S', 'whydra': 'Whydra CUDA'}


def md_sections(source):
    sections = {}
    rows = []
    for line in [*source.splitlines(), '']:
        if line.startswith('|'):
            rows.append([t.strip() for t in line.strip('|').split('|')])
        elif rows:
            sections[rows[0][0], tuple(rows[0][1:])] = rows[2:]
            rows = []
    return sections


def summary(values):
    nums = [n for n in values if n is not None and math.isfinite(n)]
    return f'{statistics.median(nums):.4g} ({len(nums)})' if nums else '—'


def scored(row, data, name):
    value = data.get(name, {})
    return value.get('value') if value.get('status') == 'ok' else None


def paired_graphs(z):
    import numpy as np
    names=set(z.namelist())
    prefix=json.loads(z.read('snapshot.json'))['path'].rstrip('/')+'/'
    pairs=defaultdict(dict)
    for path in sorted(names):
        if not path.startswith(prefix): continue
        parts=path[len(prefix):].split('/')
        if len(parts)!=5 or parts[0] not in ('cold','warm') or parts[1] not in ('results','retries') or parts[2]!='settings' or parts[4]!='record.json':
            continue
        mode,phase,_,tid,_=parts
        rec=json.loads(z.read(path))
        task,r=rec['task'],rec['result']
        native=path.removesuffix('record.json')+'native-graph.npz'
        if native not in names:
            assert r['status'] not in {'ok','invalid_graph'}, (tid,mode,'missing native graph')
            continue
        with np.load(io.BytesIO(z.read(native)),allow_pickle=False) as arrays:
            nodes=arrays['nodes'].tolist()
            matrix=arrays['matrix']
            assert nodes==task['nodes'] and matrix.shape==(len(nodes),len(nodes))
            assert not np.any(np.diag(matrix))
            assert np.array_equal(matrix!=0,matrix.T!=0)
            whydra=task['library']=='whydra-cuda'
            marks=({-1:'tail',1:'arrow',2:'circle'} if whydra else {1:'tail',2:'arrow',3:'circle'})
            assert set(np.unique(matrix))<=set(marks)|{0}
            values={}
            for i,j in zip(*np.nonzero(np.triu(matrix,k=1))):
                u,v=nodes[i],nodes[j]
                a,b=(marks[matrix[j,i]],marks[matrix[i,j]]) if whydra else (marks[matrix[i,j]],marks[matrix[j,i]])
                if u>v: u,v,a,b=v,u,b,a
                values[u,v]=(a,b)
            if r.get('graph'):
                actual={(e['source'],e['target']):(e['source_endpoint'],e['target_endpoint']) for e in r['graph']['edges']}
                assert values==actual,(tid,mode,'native and exported graph disagree')
            pairs[phase,tid][mode]=(r['status'], hashlib.sha256(matrix.tobytes(order='C')).hexdigest())
    matched=[(k,v) for k,v in pairs.items() if len(v)==2]
    changed=[k for k,v in matched if v['cold']!=v['warm']]
    print('Paired native outputs',len(matched),'mismatched',len(changed))
    if changed:
        print('Measured cold/warm native graph differences:',changed)


def quicklook(z, prefix, mode, man, interim):
    names = set(z.namelist())
    def read(name):
        return json.loads(z.read(prefix + name))
    expected_hash = next(c for c in man if c['variables']==10)['files']['data.npy']
    outcomes = defaultdict(dict)
    audit = defaultdict(list)
    observed={}
    unmeasured={}
    waiting=0

    def fit_details(raw, task):
        d = raw['details']
        assert d['warmups'] == int(mode == 'warm') and d['timing_mode'] == mode
        assert d['target_seed'] == task['seed']
        if mode == 'warm':
            assert d['warmup_seed'] == 0 and d['warmup_data_sha256'] == expected_hash
            assert d['warmup_seconds'] > 0
        t=d['fit_end_perf_counter'] - d['fit_start_perf_counter']
        assert t > 0 and t <= raw['total_seconds'] and t == raw['attempt_fit_seconds']
        if raw.get('fit_seconds') is not None:
            assert t == raw['fit_seconds']
        if raw['status'] in {'ok','invalid_graph'}:
            assert d['execution']['verified']
    for phase, scored_dir in [('results','metrics'),('retries','retry-metrics')]:
        if interim and prefix+phase+'/manifest.json' not in names:
            continue
        tasks = read(f'{phase}/manifest.json')['tasks']
        scores = {r['id']:r for r in read(f'{scored_dir}/metrics.json')['attempts'] if r['current']} if prefix+scored_dir+'/metrics.json' in names else {}
        assert scores or interim
        policy = read(f'{phase}/policy.json') if prefix+phase+'/policy.json' in names else {}
        expected={(a,src,n,seed) for src,algos in ALGORITHMS.items() for a in algos for n in SIZES for seed in range(5)}
        assert {(t['algorithm'],t['library'],len(t['nodes']),t['seed']) for t in tasks}==expected and len(tasks)==150
        for task in tasks:
            tid = task['id']
            key = task['algorithm'], LIBS[task['library']], len(task['nodes']), task['seed']
            s = scores.get(tid)
            rec = f'{phase}/settings/{tid}/record.json'
            if prefix + rec in names:
                record=read(rec)
                assert record['task']==task and task['timing_mode']==mode
                raw=record['result']
                if s is None or s['raw_status'] != raw['status']:
                    assert interim and (s is None or s['raw_status']=='not_run')
                    s={'outcome':{'outcome':'unscored'},'resources':{},'quality':{}}
                if raw.get('graph_hash'):
                    enc=json.dumps(raw['graph'], sort_keys=True,separators=(',',':')).encode()
                    assert hashlib.sha256(enc).hexdigest()==raw['graph_hash']
                if 'attempt_fit_seconds' in raw:
                    fit_details(raw, task)
                if raw['status']!='timeout':
                    verdict=s['outcome']['outcome']
                    audit[key[:2]].append((verdict,raw['status']=='ok'))
                outcomes[key] = (raw, s, task['limits']['timeout_seconds'])
                observed[phase,key]=raw['status']
            else:
                status=policy.get(tid,{}).get('status','not_run')
                unmeasured[phase,key]=status
                if status=='timeout_inferred':
                    outcomes[key] = ({'status':status}, None, None)

    time_cells, valid, memory, quality, skeleton = {}, {}, {}, {}, {}
    alg_lib=[(a,LIBS[src]) for src,algos in ALGORITHMS.items() for a in algos]
    for alg,lib in alg_lib:
        scores=audit[alg,lib]
        valid[alg,lib,mode] = [f'{sum(s=="passed" for s,_ in scores)}/{len(scores)}' if scores else '—',
                               str(sum(acc and s not in {'passed','rejected_posthoc'} for s,acc in scores))]
    for (alg,lib,n) in ((a,l,n) for a,l in alg_lib for n in SIZES):
        ids=[(alg,lib,n,s) for s in range(5)]
        eligible=any(observed.get(('results',k))=='timeout' for k in ids)
        remaining=sum((eligible or (('results',k) not in observed and unmeasured.get(('results',k))!='skipped_after_repeat_zero_timeout'))
                      and ('retries',k) not in observed and unmeasured.get(('retries',k)) not in {'timeout_inferred','skipped_after_repeat_zero_timeout'} for k in ids)
        waiting+=remaining
        recs = [outcomes[alg,lib,n,s] for s in range(5) if (alg,lib,n,s) in outcomes]
        accepted = [(r,s) for r,s,_ in recs if r['status']=='ok' and r.get('graph_hash')]
        if accepted:
            value = f"{statistics.median(r['fit_seconds'] for r,s in accepted):.4g}"
            if any(s['outcome']['outcome']=='rejected_posthoc' for r,s in accepted): value += '†'
            if any(s['outcome']['outcome'] not in {'passed','rejected_posthoc'} for r,s in accepted): value += '?'
            if len(accepted)<5: value += f' ({len(accepted)}/5)'
        elif not recs:
            value='—'
        elif all(r['status'] in {'timeout','timeout_inferred'} for r,s,_ in recs):
            limits = sorted({lim for r,s,lim in recs if r['status']=='timeout'})
            value = '/'.join(f'{lim:,}' for lim in limits)+' (TMO)' if limits else 'TMO (inferred)'
        elif all(r['status']=='invalid_graph' or (r.get('stage')=='measured_fit' and any(v in r.get('error','').lower() for v in ('invalid cpdag','invalid pag','directed cycle'))) for r,_,_ in recs):
            value=f"{statistics.median(r.get('fit_seconds') or r['attempt_fit_seconds'] for r,_,_ in recs):.4g}<sup>++</sup>"
            if len(recs)<5: value += f' ({len(recs)}/5)'
        else:
            value='×'
        if remaining and value!='—': value+='‡'
        time_cells[alg,lib,mode,n] = value
        if n in (100,500) and accepted:
            vals = [summary(scored(s,s['resources'],k) for _,s in accepted) for k in ('peak_rss_mib','peak_accelerator_mib')]
            vals.append(summary(r['details']['torch_peak_allocated_bytes']/2**20 for r,s in accepted))
            if any(v != '—' for v in vals): memory[alg,lib,mode,n] = vals
        qual = []
        for k in ('skeleton_f1','endpoint_shd','sid_whydra'):
            ref = 'sid_reference' if k=='sid_whydra' else 'reference'
            vals = []
            for r,s in accepted:
                q = s['quality']
                validation=q.get('validation',{})
                if (s['outcome']['outcome']=='passed' and all(validation.get(k,{}).get('value') is True and
                    validation[k].get('status')=='ok' for k in ('prediction',ref))):
                    vals.append(scored(s,q['metrics'],k))
            qual.append(summary(vals))
        if any(v != '—' for v in qual): quality[alg,lib,mode,n] = qual
    for case in man:
        n=case['variables']
        files=[f'skeleton/{case["id"]}/repeat-{s}/comparison.json' for s in range(5)]
        pairs=[read(f) for f in files if prefix+f in names]
        eq=sum(p.get('skeleton_symmetric_difference')==0 for p in pairs)
        waiting+=2*(5-len(pairs))
        for arm in ('cupc','whydra'):
            lib=LIBS[arm]; raw=[p['records'][arm] for p in pairs]
            if not raw:
                time_cells['PC skeleton',lib,mode,n]='—'
                continue
            assert all(r['status']=='ok' for r in raw)
            for pair,r in zip(pairs,raw):
                d=r['details']
                assert d['warmups']==int(mode=='warm') and d['measured_seed']==pair['repeat_seed']
                assert d['fit_end_perf_counter']-d['fit_start_perf_counter']==r['seconds']
                if mode=='warm': assert d['warmup_completed'] and d['warmup_data_sha256']==expected_hash
            time_cells['PC skeleton',lib,mode,n]=f"{statistics.median(r['seconds'] for r in raw):.4g}"
            if len(raw)<5: time_cells['PC skeleton',lib,mode,n]+=f' ({len(raw)}/5)‡'
            skeleton[lib,mode,n]=[summary(r['metrics'][k] for r in raw) for k in ('skeleton_f1','adjacency_shd')]+[f'{eq}/{len(raw)}']
            if n in (100,500):
                rss=summary(r['details']['process_lifetime_peak_rss_bytes']/2**20 for r in raw)
                alloc=summary(r['details']['torch_peak_allocated_bytes']/2**20 for r in raw) if arm=='whydra' else '—'
                memory['PC skeleton',lib,mode,n]=[rss,'—',alloc]
    return (time_cells, valid, memory, quality, skeleton),waiting


def check(archive, markdown, data, interim):
    validate(archive, data, interim)
    isolation(archive)
    proof=continuity(archive,False)
    assert proof and all(trial['ok'] for trial in proof),[r for r in proof if not r['ok']]
    doc=markdown.read_text()
    assert ('Interim checkpoint.' in doc)==interim
    sections=md_sections(doc)
    matched=[s for (first,rest),s in sections.items() if first=='Algorithm / stage' and rest[:2]==('Library','Mode') and rest[2:] == tuple(map(str,SIZES))]
    assert len(matched)==1 and len(matched[0])==14
    expected=[{} for _ in range(5)]
    with zipfile.ZipFile(archive) as z:
        sums=json.loads(z.read('SHA256SUMS.json'))
        assert set(z.namelist())==set(sums)|{'SHA256SUMS.json','snapshot.json'}
        assert all(hashlib.sha256(z.read(p)).hexdigest()==sha for p,sha in sums.items())
        paired_graphs(z)
        for m in ['cold','warm']:
            marker=m+'/results/manifest.json'
            name,=[n for n in z.namelist() if n.endswith(marker)]
            src=name.removesuffix('results/manifest.json')
            tables,pending=quicklook(z,src,m, json.loads((data/'manifest.json').read_bytes())['cases'],interim)
            if interim: assert f'{m} has {pending} outstanding slots' in doc,(m,pending)
            else: assert pending==0
            for dest,table in zip(expected,tables): dest.update(table)
    actual=[{} for _ in range(5)]
    for first,rest in sections:
        for row in sections[first,rest]:
            if 'Mode' not in rest: continue
            if first=='Algorithm / stage' and rest[2:] == tuple(map(str,SIZES)):
                for n,t in zip(SIZES,row[3:]): actual[0][(*row[:3],n)]=t
            elif 'Awaiting audit' in rest: actual[1][tuple(row[:3])]=row[3:]
            elif 'Process RSS' in rest: actual[2][(*row[:3],int(row[3]))]=row[4:]
            elif 'SIDWhydra' in rest: actual[3][(*row[:3],int(row[3]))]=row[4:]
            elif 'Adjacency SHD' in rest: actual[4][(*row[:2],int(row[2]))]=row[3:]
    for label,want,seen in zip(('times','validity','memory','quality','skeleton'),expected,actual):
        assert want==seen, (label,[(key,want.get(key),seen.get(key)) for key in want.keys()|seen.keys() if want.get(key)!=seen.get(key)][:20])
        print(label,len(want),'entries matched')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip',type=Path)
    parser.add_argument('markdown',type=Path)
    parser.add_argument('--data',type=Path,default=Path('mixed-paper-inputs'))
    parser.add_argument('--interim',action='store_true')
    args=parser.parse_args()
    check(args.zip,args.markdown,args.data,args.interim)
