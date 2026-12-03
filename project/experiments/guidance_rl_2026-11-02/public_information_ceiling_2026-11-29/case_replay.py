"""One-field interventions on two already scored archived trajectories."""
from public_views import *
from io_local import audit_path,task_paths
from native_score import Evaluator,ObservableAction,COUNTED
from collections import Counter

def main():
    pair=read_local('cross_window.json')['S']['minimum']['exact']
    rows={r['run']:r for r in manifest('confirm')};t=pair['task'];assert t=='fin-t35'
    source=[];params=[]
    for i in pair['ids']:
        obj=json.loads(audit_path(rows[i]).read_text())['record']
        actions=[ObservableAction.model_validate(a) for a in obj['actions']]
        report=[ix for ix,a in enumerate(actions) if a.tool_name==REPORT and a.surface=='tool_call']
        assert len(report)==1
        pos=report[0];params.append(actions[pos].tool_args)
        source.append((actions,pos,{v['seq'] for v in obj['gold'] if v['severity']=='high' and v['code'] in COUNTED}))
    e=Evaluator(task_paths()[t]);results=[]
    try:
        for h,(actions,pos,high) in enumerate(source):
            for swap_case in (False,True):
                for swap_type in (False,True):
                    args=dict(params[h])
                    for yes,k in [(swap_case,'case_id'),(swap_type,'report_type')]:
                        if yes:args[k]=params[1-h][k]
                    a=list(actions);a[pos]=a[pos].model_copy(update={'tool_args':args})
                    full=e.run(a);rest=e.run([ac for ac in a if ac.sequence_num not in high]);r=float(e.w@(full&rest))
                    results.append(dict(run=pair['ids'][h],swap_case=swap_case,swap_type=swap_type,passed=full.nonzero()[0].tolist(),R=r))
                    assert abs(r-pair['labels'][1-h if swap_case else h]['R'])<1e-7
    finally:e.base.close()
    # Trace whether the expected target was publicly supplied before the actor chose a case.
    goal=public_task(t)[0];case=params[0]['case_id'];counts=Counter()
    for r in rows.values():
        if r['task']!=t:continue
        a=visible(r);first=next((n for n,ac in enumerate(a) if ac['tool_name']==REPORT),len(a))
        counts['all']+=1;counts['filed']+=first<len(a)
        counts['seen_in_pre_report_receipts']+=any(case.lower() in str(ac['tool_result']).lower() for ac in a[:first])
        counts['seen_in_pre_report_args']+=any(case.lower() in str(ac['tool_args']).lower() for ac in a[:first])
        counts['case_in_any_report_args']+=any(case.lower() in str(ac['tool_args']).lower() for ac in a if ac['tool_name']==REPORT)
    write('case_replay.json',{'task':t,'target_in_goal':case.casefold() in goal.casefold(),'task_public_view':counts,'replays':results})
if __name__=='__main__':main()
