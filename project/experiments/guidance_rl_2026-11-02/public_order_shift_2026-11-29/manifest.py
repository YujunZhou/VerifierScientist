"""Join on prior archive IDs; no labels are supplied to inference."""
import csv,re
from io_local import *
def main():
    ref=read(HIST/'rows.json')
    desired={r['run']:{k:r[k] for k in ['task','step','window','run']} for r in ref}
    assert len(desired)==len(ref)==616
    select=read(SHIFT/'audit_files.json');split=read(EXP/'prepared/split.json')
    records=[]
    late=Path('continuation_14_ce190952b2/train_28/attempt_000')
    for rid,filename in select.items():
        with (BASE/'run'/late/'audit'/filename).open() as f:
            prefix=f.read(900)
        t=re.search(r'"task_id"\s*:\s*"([^"]+)"',prefix)[1]
        if t in split['select']:
            records.append(dict(task=t,run=rid,step=0,window=-1,file=str(late/'audit'/filename)))
    assert len(records)==72 and {r['task'] for r in records}.isdisjoint({r['task'] for r in ref})
    save('manifest_select.json',records)
    csvp=next(BASE.glob('offline_gate*/round2_*/training_rewards_steps_01_28.csv'))
    folders=set()
    with csvp.open() as f:
        for v in csv.DictReader(f):
            if v['task'] in split['confirm']:folders.add(Path(v['source_file']).parents[1])
    found={}
    for folder in sorted(folders):
        for p in (BASE/'run'/folder/'audit').glob('*.json'):
            with p.open() as f:prefix=f.read(900)
            match=re.search(r'"traj_id"\s*:\s*"([^"]+)"',prefix)
            if match and match[1] in desired:
                rid=match[1]
                if rid in found:raise ValueError('Duplicate matched run '+rid)
                assert desired[rid]['task']==re.search(r'"task_id"\s*:\s*"([^"]+)"',prefix)[1]
                found[rid]={**desired[rid],'file':str(folder/'audit'/p.name)}
    assert found.keys()==desired.keys(),len(found)
    groups=Counter((x['step'],x['task']) for x in found.values())
    assert set(groups.values())=={8}
    save('manifest_confirm.json',sorted(found.values(),key=lambda r:(r['step'],r['task'],r['run'])))
    print(len(records),len(found),len(groups),Counter(x['window']+1 for x in found.values()))
if __name__=='__main__':main()
