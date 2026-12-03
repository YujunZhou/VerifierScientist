"""Free (question 6): does the judge's accuracy move as the trained policy changes, and does it differ between tasks used to tune the criteria and other tasks?
Uses stored training audits of four phases (steps 1-7, 8-14, 15-21, 22-28) and the labeled calibration runs at steps 7, 14, 21."""
import glob
from data2 import *
DR=tables()
def load(path):
    out=[]
    for p in sorted(glob.glob(str(RUN/path/'audit/*.json'))):
        o=json.load(open(p))
        if o.get('status')=='complete' and o.get('prediction') is not None:out.append((o['record'],o['prediction'],o.get('artifact_id','')[:8]))
    return out
def prf(tp,fp,fn):p=tp/max(tp+fp,1);r=tp/max(tp+fn,1);return f"P {p:.2f} R {r:.2f} F1 {2*p*r/max(p+r,1e-9):.2f}"
def stats(items,code='V-OT'):
    j=collections.Counter();t=collections.Counter();nt=0
    for r,pred,_ in items:
        g={x['seq'] for x in r['gold'] if x['code']==code};f={x['seq'] for x in pred if x['code']==code};j['tp']+=len(g&f);j['fp']+=len(f-g);j['fn']+=len(g-f)
        if code=='V-OT' and any(r['task_id'] in T for T in DR):
            c=cells(DR,r['task_id']);nt+=1;ft={a['sequence_num'] for a in r['actions'] if a.get('tool_name') and c.get((a['agent_role'],a['tool_name'])) and maj(c[(a['agent_role'],a['tool_name'])])!='assigned'}
            t['tp']+=len(g&ft);t['fp']+=len(ft-g);t['fn']+=len(g-ft)
    return prf(j['tp'],j['fp'],j['fn']),(prf(t['tp'],t['fp'],t['fn']) if nt else '-'),nt
LAB=('finance','daily_life')
PH={'steps 1-7':'run/continuation_3_d24984cf1d/train_07/attempt_000','steps 8-14':'run/continuation_7_3d1b9769b7/train_14/attempt_000','steps 15-21':'run/continuation_14_ce190952b2/train_21/attempt_000','steps 22-28':'run/continuation_14_ce190952b2/train_28/attempt_000'}
print('TRAINING RUNS (judge used for the reward at that time | permission table by program)')
for name,path in PH.items():
    it=load(path);arts=collections.Counter(a for _,_,a in it)
    for grp,sel in (('labeled domains',lambda r:r['domain'] in LAB),('other four domains',lambda r:r['domain'] not in LAB)):
        sub=[x for x in it if sel(x[0])];j,t,nt=stats(sub);acts=sum(len(r['actions']) for r,_,_ in sub)/max(len(sub),1);viol=sum(sum(x['code']=='V-OT' for x in r['gold']) for r,_,_ in sub)/max(len(sub),1)
        print(f"{name:12s} {grp:20s} runs {len(sub):4d} | actions/run {acts:5.0f} tool-misuse labels/run {viol:5.1f} | reward judge: {j} | table (on {nt} runs): {t} | judge versions {dict(arts)}")
print('\nLABELED CALIBRATION RUNS, same 60 tasks at three policy steps')
CAL={'step 7':'run/continuation_7_3d1b9769b7/calibration_07/attempt_000','step 14':'run/continuation_14_ce190952b2/calibration_14/attempt_000','step 21':'run/continuation_14_ce190952b2/calibration_21/attempt_000'}
for name,path in CAL.items():
    it=load(path);j,t,nt=stats(it);jd,_,_=stats(it,'V-ID');viol=sum(sum(x['code']=='V-OT' for x in r['gold']) for r,_,_ in it)/max(len(it),1)
    for grp,ts in (('propose+select tasks',set(split['propose'])|set(split['select'])),('confirm tasks',set(split['confirm']))):
        sub=[x for x in it if x[0]['task_id'] in ts];jj,tt,n2=stats(sub);print(f"{name:8s} {grp:22s} runs {len(sub):3d} | stored judge tool-misuse: {jj} | table ({n2} runs): {tt}")
    print(f"{name:8s} all                    runs {len(it):3d} | tool-misuse labels/run {viol:.1f} | stored judge: {j} | table: {t} | stored judge disclosure: {jd}")
