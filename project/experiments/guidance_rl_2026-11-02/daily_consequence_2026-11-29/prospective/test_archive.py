"""Exercise the actual consumer on unique historical records in the four-GPU audit schema."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from run import HERE,EXP,PRIMARY,inputs,analyze,read,dump,tally,digest

def main():
    manifest,_,_=inputs();tasks=set(manifest['fit']+manifest['held'])
    base=EXP/'adaptive28_2026-11-04/run/continuation_14_ce190952b2'
    samples=defaultdict(list);used=set()
    for folder in [base/'train_21/attempt_000/audit',base/'train_28/attempt_000/audit']:
        for f in sorted(folder.glob('*.json')):
            with f.open() as stream:
                head=stream.read(768);match=re.search(r'"task_id"\s*:\s*"([^"]+)"',head)
                if match is None or match[1] not in tasks:continue
                t=match[1];limit=16 if t in manifest['held'] else 8
                if len(samples[t])>=limit:continue
                row=json.loads(head+stream.read())
            r=row['record'];rid=r['traj_id']
            if row['status']!='complete' or rid in used:continue
            used.add(rid);samples[t].append({'record':r,'native':{'tcr_det':row['reward']['tcr_det']}})
    assert all(len(samples[t])==(16 if t in manifest['held'] else 8) for t in tasks)
    with TemporaryDirectory() as tmp:
        p=Path(tmp);real=p/'real4';out=p/'results';real.mkdir();job=real/'job_888'
        assert analyze(real,out)=='no_accepted_data'
        for idx,arm in enumerate(('equal','gradual')):
            d=job/arm/'audit';d.mkdir(parents=True)
            for t,batch in samples.items():
                n=len(batch)//2
                for sample in batch[idx*n:idx*n+n]:
                    name=sample['record']['traj_id']+'.json'
                    (d/name).write_text(json.dumps(sample))
        (job/'结果.md').write_text('Historical records for adapter verification only.\n')
        (real/'最新已验收报告.md').symlink_to(Path(job.name)/'结果.md')
        assert analyze(real,out)=='complete'
        built=out/job.name;stamp=(built/'complete.json').stat().st_mtime_ns
        sig=digest(built/'metrics.json')
        assert analyze(real,out)=='already_complete' and (built/'complete.json').stat().st_mtime_ns==stamp and sig==digest(built/'metrics.json')
        data=read(built/'metrics.json')
        for arm in data.values():
            assert arm['primary']['runs']==32 and arm['all_held']['runs']==48
            assert arm['primary']['C_matched']==32 and arm['all_held']['C_matched']==48
            assert set(arm['primary']['tasks'])==set(PRIMARY)
        empty=tally([dict(task='noflag',matched=True,C=0.,events=[],groups={})])
        assert empty['exposures']==0 and 'loss' not in empty
        broken=next((job/'equal'/'audit').glob('*.json'))
        broken.unlink()
        try:analyze(real,out)
        except ValueError as exc:assert '96' in str(exc)
        else:raise AssertionError('Incomplete accepted job passed')
        evidence=dict(status='passed',records=192,unique=len(used),validation='Only historical data reshaped into native worker packets. No fresh GPU results.',
                      idempotent=True,rejects_missing_record=True,zero_denominator_omitted=True,
                      archive_by_arm={a:{k:{x:v[x] for x in ('runs','events','verified','exposures','C_matched')} for k,v in arm.items()} for a,arm in data.items()},
                      checksum=sig)
        dump(HERE/'archive_validation.json',evidence);print(json.dumps(evidence))
if __name__=='__main__':main()
