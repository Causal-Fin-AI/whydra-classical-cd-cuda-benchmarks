"""Verify that each published fit or skeleton pair has an accepted, qualifying telemetry trace."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import zipfile


def verify(archive):
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        snap = json.loads(z.read('snapshot.json'))
        prefix = snap['path'].rstrip('/') + '/'
        guard = prefix + 'gpu-isolation/'
        cfg = json.loads(z.read(guard+'protocol.json'))
        assert cfg['preflight_limit_percent'] == 15 and cfg['preflight_consecutive_samples'] == 10
        assert cfg['external_single_sample_percent'] == 70 and cfg['external_streak_percent'] == 25
        assert cfg['postflight_samples'] == 3 and cfg['unattributed_board_percent'] == 60
        events = defaultdict(list)
        for line in z.read(guard+'ledger.jsonl').splitlines():
            e = json.loads(line)
            events[e['key'],e['trial']].append(e)
        pubs = {}
        for name in sorted(n for n in names if n.startswith(prefix)):
            parts = name[len(prefix):].split('/')
            if len(parts) != 5 or parts[0] not in ('warm','cold'):
                continue
            mode,phase,a,b,file = parts
            if phase in ('results','retries') and a=='settings' and file=='record.json':
                key = '/'.join((mode,phase,b))
            elif phase=='skeleton' and file=='comparison.json':
                key = '/'.join((mode,phase,a,b))
            else:
                continue
            f = name.rsplit('/',1)[0]+'/gpu-isolation.json'
            cert = json.loads(z.read(f))
            assert cert['key']==key and key not in pubs
            trial = cert['trial']
            pubs[key]=trial
            ledger = events[key,trial]
            assert [e['state'] for e in ledger]==['waiting_for_idle','admitted_to_run','accepted_measurement'],(key,trial,ledger)
            trace = f'checks/{key}/{trial}/samples.jsonl'
            assert cert['trace']==trace and all(e['samples']==trace for e in ledger)
            rows = [json.loads(b) for b in z.read(guard+trace).splitlines()]
            assert all(b['utc'] >= a['utc'] for a,b in zip(rows, rows[1:]))
            counts = dict(Counter(r['phase'] for r in rows))
            assert counts==cert['sample_counts']==ledger[-1]['counts']
            seq = [r['phase'] for r in rows]
            assert seq==sorted(seq,key=('pre','worker','post').index)
            pre = [r for r in rows if r['phase']=='pre'][-10:]
            post = [r for r in rows if r['phase']=='post']
            worker = [r for r in rows if r['phase']=='worker']
            assert len(pre)==10 and pre[-1]['utc']-pre[0]['utc'] >= 8.95
            assert len(post)==3 and post[-1]['utc']-post[0]['utc'] >= 1.95
            assert all('error' not in r and r['external_sm'] <= 15 and r['board_sm'] <= 15 for r in pre)
            assert all('error' not in r and r['external_sm'] < 25 and r['board_sm'] <= 15 for r in post)
            assert worker and all(row['utc'] >= ledger[1]['utc'] for row in worker)
            assert max(row['utc'] for row in post) <= ledger[-1]['utc']
            ext, unknown, missing = 0,0,0
            cursor=0
            for r in worker:
                if 'error' in r:
                    missing+=1
                    assert missing<2,(key,'missing telemetry',r)
                    continue
                missing=0
                assert r['latest_driver_timestamp_us'] >= cursor
                if r['fresh_pid_samples']:
                    assert r['latest_driver_timestamp_us'] > cursor
                cursor=r['latest_driver_timestamp_us']
                assert r['external_sm']<70
                ext=ext+1 if r['external_sm']>=25 else 0
                unknown=unknown+1 if r['board_sm']>=60 and r['owned_sm']<15 and r['external_sm']<25 else 0
                assert ext<3 and unknown<6,(key,'contaminated worker',r)
        for (key,trial), ledger in events.items():
            if ledger[-1]['state']=='accepted_measurement':
                assert pubs.get(key)==trial,(key,trial,'accepted trial missing canonical receipt')
            elif ledger[-1]['state']=='excluded':
                assert pubs.get(key)!=trial and ledger[-1].get('reason')
        print('Independently verified isolated published trials',len(pubs),
              'excluded',sum(e[-1]['state']=='excluded' for e in events.values()))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip',type=Path)
    verify(parser.parse_args().zip)
