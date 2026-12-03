from collections import Counter,defaultdict
from contract import *
from local_contract import compile_public_contract,check_public_contract
from public_score import visible
def main():
    result={}
    for g in ('select','confirm'):
        metrics=read('metrics_'+g+'.json');truth={r['run']:r['local_truth'] for r in metrics['rows']}
        raw={r['run']:r for r in manifest(g)};R={r['run']:r['R'] for r in metrics['bounds']}
        cc=read('revised_contracts_'+g+'.json');db=read('bank_'+g+'.json')
        c=Counter();ex={};old=read('public_'+g+'.json');win=read('selection.json')['winner'];was={r['run']:r['arms'][win]['status'] for r in old}
        published={};final_cache={}
        for t in cc:final_cache[t]=compile_public_contract(yaml.safe_load(task_paths()[t].read_text())['goal'])
        save('final_contracts_'+g+'.json',final_cache)
        for r in read('revised_public_'+g+'.json'):
            i,t=r['run'],r['task'];s=r['result']['status'];ok=truth[i] is True
            c['runs']+=1;c[s]+=1;c['correct']+=s=='verified' and ok;c['error']+=s=='verified' and not ok
            c['kept_old_correct']+=was[i]=='verified' and ok and s=='verified'
            c['added_correct']+=was[i]!='verified' and ok and s=='verified'
            v=R[i];n=cc[t]['numbered_steps'];lo,hi=r['result']['bound_stress'];c['bound_miss']+=not lo-1e-8<=v<=hi+1e-8;c['width_sum']+=hi-lo
            if n:
                oracle_lo,oracle_hi=(1/n,1) if ok else (0,1-1/n)
                c['oracle_bound_miss']+=not oracle_lo-1e-8<=v<=oracle_hi+1e-8
            if ok and abs(v)<1e-8:ex.setdefault('positive_R0',{'task':t,'run':i,'R':v})
            if not ok and v>1-1e-8:ex.setdefault('negative_R1',{'task':t,'run':i,'R':v})
            actual={a['seq']:a['truth'] for a in db[i]}
            for a in r['result']['events']:
                if a['state']=='verified':c['event_yes']+=1;c['event_correct']+=actual[a['seq']] is True
            view=check_public_contract(final_cache[t],visible(raw[i]))
            assert view['whole_reward_interval']==[0,1]
            published[i]={'status':view['scope'],'choices':view['choices']}
            c['final_yes']+=view['scope']=='verified';c['final_correct']+=view['scope']=='verified' and ok
        it=read('interventions_'+g+'.json')['cases'];lookup={a['task']:a for a in it if a['tag']=='original'}
        c['irrelevant_same']=sum(a['frozen']==lookup[a['task']]['frozen'] for a in it if a['tag']=='unrelated')
        # Record defaults of both physical outcomes with identical public submission receipts.
        defaults=defaultdict(list)
        for e in it:
            if e['tag']=='default':defaults[e['task']].append(e)
        c['default_twins']=len(defaults);c['default_same_receipt']=sum(len({e['receipt'] for e in rs})==1 for rs in defaults.values())
        c['default_diff_truth']=sum(len({e['truth'] for e in rs})==2 for rs in defaults.values())
        result[g]=dict(counts=c,examples=ex);save('final_public_'+g+'.json',published)
    save('summary.json',result)
if __name__=='__main__':main()
