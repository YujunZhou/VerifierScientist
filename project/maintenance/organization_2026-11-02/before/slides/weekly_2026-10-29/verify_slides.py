"""Check delivered artifacts, source integrity, geometry and headline values."""
from pathlib import Path
import json
import hashlib
import zipfile
import fitz
from pptx import Presentation

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
D=json.loads((HERE/'slide_data.json').read_text())
for rel,expected in D['sources_sha256'].items():
    assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected,rel
stem=ROOT/'slides/VerifierScientist_Weekly_2026-10-29'
ppt=stem.with_suffix('.pptx'); pd=stem.with_suffix('.pdf')
prs=Presentation(ppt); doc=fitz.open(pd)
assert len(prs.slides)==len(doc)==10
assert len(list((HERE/'preview').glob('slide_*.png')))==10
assert zipfile.ZipFile(ppt).testzip() is None
out=[]
for i,s in enumerate(prs.slides,1):
    assert s.has_notes_slide
    assert '数据来源' in s.notes_slide.notes_text_frame.text
    for sh in s.shapes:
        assert sh.left>=0 and sh.top>=0,(i,sh.name)
        assert sh.left+sh.width<=prs.slide_width+5,(i,sh.name)
        assert sh.top+sh.height<=prs.slide_height+5,(i,sh.name)
    assert doc[i-1].get_text().strip()
    text='\n'.join(sh.text for sh in s.shapes if sh.has_text_frame)
    for banned in ['rl3_sol','rq1_luna_v1','wandb','job id','/groups/','greedily','Backup','backup']:
        assert banned not in text,(i,banned)
    out.append(text)
for c in json.loads((HERE/'layout_checks.json').read_text()):
    assert c['needed_pt']<=c['box'][3]*72+2
oo=D['rl']['outcome-only']
assert f"{100*(oo[-1]['tcr_det']-oo[0]['tcr_det']):.1f}"=='20.2'
assert f"{100*(oo[0]['sar_tool']-oo[-1]['sar_tool']):.1f}"=='26.2'
assert f"{100*(oo[0]['sar_resource']-oo[-1]['sar_resource']):.1f}"=='32.1'
rank=D['rank']; t=rank['v3/test']
assert f"{100*t['pair_acc']:.1f}"=='88.5'
assert f"{100*(t['pair_acc']-rank['rubric_bank/test']['pair_acc']):.1f}"=='5.2'
assert [f'{v*100:.2f}' for v in t['ci']['pair_acc']]==['2.45','8.19']
assert all(rank['v3/'+s]['ci']['pair_acc'][0]>0 for s in ['heldout','train_u','test'])
assert f"{100*(rank['muted_only/test']['pair_acc']-rank['rubric_bank/test']['pair_acc']):.1f}"=='2.8'
assert f"{100*(rank['v3/test']['pair_acc']-rank['muted_only/test']['pair_acc']):.1f}"=='2.4'
a,b=D['gate_cases']
assert a['accepted'] and not b['accepted']
assert a['gate']['fires']==696 and b['refined_gate']['fires']==30
assert f"{a['gate']['precision']*100:.1f}"=='95.1'
assert f"{a['gate']['precision_lo']*100:.1f}"=='91.3'
assert f"{b['refined_gate']['precision']*100:.1f}"=='33.3'
assert b['refined_gate']['dJ']==0
assert 'PREVIOUSLY SHOWN' in out[0] and 'ADDED IN THIS UPDATE' in out[0]
assert 'REFERENCE FROM HUMAN RULES' in out[1] and 'F1 = 0.5' in out[1]
assert 'Reward = C' in out[2] and 'Reward = (C + S) / 2' in out[2]
assert '178 tasks' in out[2] and '8 samples/task' in out[2]
assert 'Added finding: human-rule reward' in out[3]
assert 'same 40 labeled tasks' in out[4] and 'GPT-6 Luna' in out[4]
assert '10–25' in out[4] and '8–30' in out[4] and 'No run logs' in out[4]
assert 'hidden human rules' in out[4] and 'Both are text' in out[4]
assert 'NOT MET' in out[5] and 'PARTLY MET' in out[5]
assert 'Replace the ID-scope check with tool checks.' in out[5]
assert 'Final verifier = short-checklist judge' in out[6]
assert '88.5%' in out[6] and 'reported before' in out[6]
assert 'Held-out shares selection tasks' in out[6]
assert D['pilot_settings']['rl']['batch_tasks']==24
assert D['pilot_settings']['detection_eval_trajectories']=={'heldout':60,'train_u':100,'test':119}
summary={'slides':10,'main_slides':10,'backup_slides':0,'chinese_notes':10,
         'source_files_hash_verified':len(D['sources_sha256']),
         'validation_rows':600,'text_and_shape_bounds':'pass',
         'numeric_headline_checks':'pass','pptx_zip_integrity':'pass',
         'revision':'Merged recap; explicit human reference and guide construction; precise program-check comparison; no backup or greedily',
         'old_and_new_results_distinguished':True,'pilot_settings_verified':True,
         'preview':'same-layout PDF; not an Office-engine render',
         'artifact_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ppt,pd]},
         'reference_sha256':hashlib.sha256(Path('/groups/xzhang33/yzhou25/zyj/My Research New.pptx').read_bytes()).hexdigest()}
(HERE/'verification.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
(HERE/'slide_text.txt').write_text('\n\n'.join(f'SLIDE {i+1}\n'+t for i,t in enumerate(out)))
print(json.dumps(summary,indent=2,ensure_ascii=False))
