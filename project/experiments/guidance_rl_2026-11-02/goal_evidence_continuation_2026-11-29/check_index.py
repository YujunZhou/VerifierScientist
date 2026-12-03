"""Exercise pending, partial, mismatched job, completed and repeated index updates."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from follow_index import step

def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))

def check():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        dest=root/'index'
        dest.mkdir()
        doc=root/'36.md'
        doc.write_text('# 既有正文\n')
        real=root/'overnight_policy_2026-11-29/real4'
        job=real/'job_fixture'
        ev=root/'verifier_evidence_2026-11-29'
        assert step(root,dest,doc)['indexed']==[]
        put(real/'watch_state.json',{'terminal':'no_accepted_data'})
        assert step(root,dest,doc)['done']
        put(job/'measurements.json',{'difference_in_differences':{k:[0,-.2,.2] for k in ['native_high','tcr_det']}})
        (job/'结果.md').write_text('fixture')
        (real/'最新已验收报告.md').symlink_to(job/'结果.md')
        assert len(step(root,dest,doc)['indexed'])==1
        a=ev/'prospective'
        put(a/'state.json',{'status':'complete','job_directory':str(root/'different')})
        (a/'新轨迹复验.md').write_text('fixture')
        assert len(step(root,dest,doc)['indexed'])==1
        put(a/'results.json',{arm:{'held':{'matched':1,'total':1,'arms':{'table/environment':{'true_positive':0,'positive':1,'false_positive':0}}}} for arm in ['equal','gradual']})
        put(a/'state.json',{'status':'complete','job_directory':str(job)})
        assert len(step(root,dest,doc)['indexed'])==2
        f=ev/'full_tables/prospective'
        put(f/'state.json',{'status':'complete','job':job.name})
        put(f/'results.json',{f'{job.name}_{arm}_held_new_to_scientist':{'scientist':{'used_with_repeats':{'tp':1,'high':2}}} for arm in ['gradual','equal']})
        (f/'研究结果.md').write_text('fixture')
        assert step(root,dest,doc)['done']
        previous=doc.read_bytes()
        assert step(root,dest,doc)['done'] and previous==doc.read_bytes() and previous.startswith('# 既有正文'.encode())
    print('pending, terminal without acceptance, partial, foreign job, complete, append-only and idempotent updates verified')
if __name__=='__main__':check()
