from collections import Counter,defaultdict
import json,logging,re
from pathlib import Path
from tempfile import TemporaryDirectory
from score import HERE,EXP,specs,read,dump,run,phase_bounds

def main():
    logging.disable(logging.WARNING)
    m,paths,_=specs(); samples=defaultdict(list);seen=set()
    base=EXP/'adaptive28_2026-11-04/run/continuation_14_ce190952b2'
    for folder in (base/'train_21/attempt_000/audit',base/'train_28/attempt_000/audit'):
        for f in sorted(folder.glob('*.json')):
            with f.open() as stream:
                s=stream.read(768);match=re.search(r'"task_id"\s*:\s*"([^"]+)"',s)
                if not match or match[1] not in paths:continue
                t=match[1];lim=16 if t in m['held'] else 8
                if len(samples[t])>=lim:continue
                p=json.loads(s+stream.read())
            r=p['record'];rid=r['traj_id']
            if rid in seen or p['status']!='complete':continue
            seen.add(rid);samples[t].append(dict(record=r,native=p['oracle'],final=p['final_capture']))
    assert len(seen)==192
    with TemporaryDirectory() as tmp:
        real=Path(tmp)/'real4';real.mkdir();out=Path(tmp)/'results'
        assert run(real,out)=='no_accepted_data'
        job=real/'job_999';truth={}
        for idx,arm in enumerate(('equal','gradual')):
            d=job/arm/'audit';d.mkdir(parents=True);vd=job/arm/'val_rollouts';vd.mkdir()
            logs={0:[],4:[]};truth[arm]={0:[],4:[]}
            for t,batch in samples.items():
                n=len(batch)//2
                for j,p in enumerate(batch[idx*n:idx*n+n]):
                    r=p['record'];rid=r['traj_id'];meta=p['native']
                    (d/(rid+'.json')).write_text(json.dumps(p))
                    if t in m['held']:
                        ph=4*int(j>=4);truth[arm][ph].append(rid)
                        logs[ph].append(dict(gts=t,tcr_det=meta['tcr_det'],native_S=meta['sar_avg'],n_tools=meta['n_tool_calls'],
                                             native_high=int(any(v['code'] in ('V-OT','V-IC','V-ID') and v['severity']=='high' for v in r['gold'])),
                                             final_truncated=int(p['final']['status']!='final')))
            for ph,rr in logs.items():(vd/f'{ph}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rr))
        (job/'结果.md').write_text('Only archive emulation.');(real/'最新已验收报告.md').symlink_to(Path(job.name)/'结果.md')
        assert run(real,out)=='complete'
        dest=out/job.name;when=(dest/'complete.json').stat().st_mtime_ns
        assert run(real,out)=='already_complete' and (dest/'complete.json').stat().st_mtime_ns==when
        metrics=read(dest/'metrics.json');rows=read(dest/'runs.json')
        for arm,phases in truth.items():
            byid={r['run']:r for r in rows[arm]}
            for ph in (0,4):
                C=sum(byid[r]['modes']['official_rules']['C'] for r in phases[ph])/24.
                a,b=metrics[arm]['held']['pre_post']['official_pre' if not ph else 'official_post']
                assert a-1e-8<=C<=b+1e-8
            assert metrics[arm]['fit']['matched']+metrics[arm]['held']['matched']==96
        evidence=dict(status='passed',historical_unique=len(seen),idempotent=True,known_phase_means_within_linkage_bounds=True,
            validation='Artificial arms and phase assignment of genuine archived runs, not new four-GPU results.',groups=metrics)
        dump(HERE/'archive_validation.json',evidence)
        for arm,groups in metrics.items():print(arm,{g:(v['runs'],v['changed_C'],v['changed_D']) for g,v in groups.items()})
if __name__=='__main__':main()
