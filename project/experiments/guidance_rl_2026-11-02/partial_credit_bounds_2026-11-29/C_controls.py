from C_rank import group_scores
from common import save
def main():
    out={}
    for relation in ['same','different']:
        rows=[{'id':'a','C':.6,'w':[.4,.2,.4],'y':.4,'unknown':['u'],'states':[0,1]},
              {'id':'b','C':.5,'w':[.4,.1,.5],'y':.4,'unknown':['u' if relation=='same' else 'v'],'states':[0,1]}]
        broad={r['id']:{'blanket_lo':0,'blanket_hi':r['C']} for r in rows}
        stats,errors,examples=group_scores(rows,broad)
        assert stats['independent']['pair_abstain']==1 and not errors
        if relation=='same':
            assert stats['joint']['pair_correct']==1 and stats['joint']['adv_correct']==2
        else:assert stats['joint']['pair_abstain']==1
        out[relation]={'independent_abstains':stats['independent']['pair_abstain'],'joint':stats['joint'],'examples':examples}
    save('C_controls.json',out)
    print('Common and distinct unknown-cell controls passed')
if __name__=='__main__':main()
