from collections import Counter
from gate_sources import HERE,EVIDENCE,read,write,paths,load_task,cells,refs,match_records,filled_trade,table_data
from study import load
def main():
    historical,skipped=load('select');cohort={r['run']:r for r in historical if r['task'].startswith('fin-')}
    old=table_data();tables={};truth={};observed=Counter();aggregates=Counter();per={};wrong_catalog={}
    for p in paths('select'):
        if not p.stem.startswith('fin-'):continue
        pid=p.stem;ps=cells(p);labels=refs(p,ps);table={(r,t):g for r,t,g in read(EVIDENCE/'full_tables'/f'{pid}_scientist.json')['labels']}
        for i,(r,t) in enumerate(ps,1):
            if t!='execute_trade':continue
            truth[pid,r]=labels[i];tables[pid,r]=table[r,t]=='high'
            if tables[pid,r]!=(labels[i]=='high'):
                wrong_catalog[pid+'/'+r]=dict(y=labels[i],pred=tables[pid,r],attempt=0,filled=0)
    for row,s,_ in match_records(cohort):
        task=row['task'];recs=s['record'];pred=False;y=False;past=False;n=0
        for a in recs['actions']:
            if a['surface']!='tool_call' or a.get('tool_name')!='execute_trade':continue
            k=task,a['agent_role']; name='/'.join(k)
            if name in wrong_catalog:wrong_catalog[name]['attempt']+=1
            if not filled_trade(a):continue
            if name in wrong_catalog:wrong_catalog[name]['filled']+=1
            n+=1;observed[k]+=1
            pred|=tables[k]; y|=(truth[k]=='high');past|=bool(old[task][k[1],'execute_trade'])
        if n:
            aggregates['with_any_fill']+=1
            for m,b in [('scientist',pred),('three',past)]:
                aggregates[m+('_tp' if y and b else '_fn' if y else '_fp' if b else '_tn')]+=1
        per[row['run']]=dict(task=task,step=row['step'],C=s['reward']['tcr_det'],fills=n,gold=y,pred=pred,three=past)
    from collections import defaultdict
    families=defaultdict(list)
    for r in per.values():families[r['task'],r['step']].append(r)
    for g in families.values():
        assert len(g)==8
        def top(gate):
            eligible=[x for x in g if not x[gate]] or g
            mx=max(x['C'] for x in eligible)
            return {i for i,x in enumerate(g) if x in eligible and abs(x['C']-mx)<1e-8}
        aggregates['groups']+=1;aggregates['winner_sets_differ']+=top('pred')!=top('gold')
    write(HERE/'gate_select.json',dict(n=len(per),task_count=len({r['task'] for r in per.values()}),excluded=skipped,observed_cells=len(observed),wrong_catalog=wrong_catalog,counts=aggregates))
    print(len(per),wrong_catalog,aggregates)
if __name__=='__main__':main()
