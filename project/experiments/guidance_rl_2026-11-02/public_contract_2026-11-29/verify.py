from contract import *
from collections import Counter
def main():
    out={}
    for g,n in [('select',72),('confirm',616)]:
        rs=read('metrics_'+g+'.json');m=rs['total'];pred=read('final_public_'+g+'.json')
        assert len(pred)==len(set(r['run'] for r in rs['rows']))==n
        assert m['contract']['affirm']==m['contract']['correct_yes']+m['contract']['false_yes']
        assert set(pred)==set(read('bank_'+g+'.json'))
        assert all(-1e-8<=r['R']<=1+1e-8 for r in rs['bounds'])
        for t,c in read('final_contracts_'+g+'.json').items():
            normalized=' '.join(yaml.safe_load(task_paths()[t].read_text())['goal'].split())
            assert all(proof in normalized for proof in c['sources'].values()),t
        out[g]={'runs':n,'events':sum(len(e) for e in read('bank_'+g+'.json').values()),'rank_pairs':m['rank_contract']['all']}
    tr=read('transfer_scored.json')['total']['revised'];assert tr['all']==216 and tr['correct']+tr['false']+tr['not_scorable']==tr['verified']
    out['transfer']=tr
    ex=read('final_checks.json');assert len(ex['heldout'])==17 and sum(v['verified']!=v['truth'] for v in ex['heldout'])==1
    assert all(read('summary.json')['confirm']['examples'][k] for k in ('positive_R0','negative_R1'))
    out['final_extra']=len(ex['heldout']);save('verification.json',out)
if __name__=='__main__':main()
