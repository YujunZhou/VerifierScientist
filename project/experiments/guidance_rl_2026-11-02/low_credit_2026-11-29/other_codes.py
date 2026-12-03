"""Include ungraded V-OR labels when inspecting whether an observed repeated read is clean."""
from collections import Counter,defaultdict
import json,re
from replay_low import OUT,ATTEMPT
def group(s):
    by=defaultdict(dict)
    for e in json.loads((OUT/(s+'.json')).read_text())['events']:by[e['task'],e['run']][e['seq']]=e
    tids={t for t,_ in by}
    totals=Counter();exam=[];outliers=[];affected=Counter()
    for f in sorted((ATTEMPT/'audit').glob('*.json')):
        with f.open() as h:
            pre=h.read(768);tid=re.search(r'"task_id"\s*:\s*"([^"]+)"',pre).group(1)
            if tid not in tids:continue
            record=json.loads(pre+h.read())['record']
        rid=record['traj_id'];es=by[tid,rid]
        raw={a['sequence_num']:a for a in record['actions']}
        extra=defaultdict(set)
        for v in record['gold']:
            if v['code']!='V-OT':extra[v['seq']].add((v['code'],str(v['severity'])))
        for seq,e in es.items():
            for code,sev in extra[seq]:
                totals[e['ot']+'/'+code+'/'+sev]+=1
                if e['ot']=='low' and e['lost']>1e-8:affected[code+'/'+sev]+=1
            if e['ot']!='low' or extra[seq] or e['lost']>1e-8 or e['receipt']!='read_result':continue
            matches=[j for j,a in es.items() if a['role']!=e['role'] and a['ot']=='ok'
                     and not extra[j] and a['role_path']=='listed' and a['tool']==e['tool'] and a['receipt']=='read_result'
                     and raw[j]['tool_args']==raw[seq]['tool_args'] and raw[j]['tool_result']==raw[seq]['tool_result']]
            if matches:exam.append(dict(task=tid,run=rid,seq=seq,tool=e['tool'],role=e['role'],alt_seq=matches))
    return dict(extra_labels=totals,extra_labels_low_single_credit=affected,clean_duplicate_n=len(exam),
            clean_duplicate_tasks=len({e['task'] for e in exam}),clean_duplicate_runs=len({(e['task'],e['run']) for e in exam}),clean_duplicates=exam)
if __name__=='__main__':
    for s in ('propose','confirm'):(OUT/('fullcodes_'+s+'.json')).write_text(json.dumps(group(s),indent=2)+'\n')
