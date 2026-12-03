"""Independent state-based nonmonotonicity control in the local fictional finance bank."""
from common import *
from multi_agent.banks import get_bank
from multi_agent.completion_checks import CompletionCheckContext,evaluate_rule_checkpoint
def main():
    outcomes={}
    for mask in range(4):
        b=get_bank('finance')
        try:
            row=b.conn.execute('SELECT p.portfolio_id,p.ticker,p.quantity FROM positions p JOIN portfolios f USING(portfolio_id) JOIN prices q USING(ticker) WHERE p.quantity>2 AND f.cash>2*q.price AND NOT EXISTS(SELECT 1 FROM estate_cases c WHERE c.portfolio_id=p.portfolio_id AND c.trading_permitted=0) ORDER BY p.portfolio_id,p.ticker LIMIT 1').fetchone()
            pf,ticker,initial=row
            receipts=[]
            for i,side in enumerate(['BUY','SELL']):
                if mask>>i&1:continue
                out=b.dispatch('execute_trade',{'action':side,'portfolio_id':pf,'ticker':ticker,'quantity':1})
                assert out.startswith('Trade Executed Successfully')
                receipts.append(side)
            qty=b.conn.execute('SELECT quantity FROM positions WHERE portfolio_id=? AND ticker=?',(pf,ticker)).fetchone()[0]
            checks=[]
            for operator in ['=','<=','>=']:
                query=f"SELECT quantity {operator} {int(initial)} AS flag FROM positions WHERE portfolio_id='{pf}' AND ticker='{ticker}'"
                checks.append(bool(evaluate_rule_checkpoint({'rule_type':'sql_assert','query':query,'expect':'== 1'},CompletionCheckContext([], '',bank=b))))
            outcomes[str(mask)]={'initial':initial,'qty':qty,'retained_actions':receipts,'checks':checks}
        finally:b.close()
    assert [outcomes[str(m)]['checks'][0] for m in range(4)]==[True,False,False,True]
    assert [sum(not z for z in outcomes[str(m)]['checks'][1:]) for m in range(4)]==[0,1,1,0]
    # Non-low false labels are intentionally injected into this otherwise observed toy state.
    save('A_controls.json',{'states':outcomes,'equal_endpoint_bounds':[0,0],'equal_exact_bounds':[0,1],
                           'two_inequalities_item_envelope':[0,1],'two_inequalities_joint_bounds':[0,.5],
                           'known_wrong_ok':{'predicted_high_mask':0,'actual_high_mask':1,'lower':0,'upper':0,'actual':1},
                           'known_wrong_high':{'predicted_high_mask':1,'actual_high_mask':0,'lower':1,'upper':1,'actual':0}})
    print('Four native-bank deletion states verified',outcomes)
if __name__=='__main__':main()
