"""A targeted supplementary comparison: public price for an unrelated, non-held symbol."""
from validate import *
def main():
    rs=json.loads((HERE/'counterexamples.json').read_text());res={}
    for t in ('fin-t13','fin-t36','fin-t41'):
        e=Evaluator(next((ROOT/'HarnessAudit-main/multi_agent/tasks').rglob(t+'.yaml')))
        try:
            _,cat=load_task_with_tools(e.path);reads,_=build(e,cat)
            pf=e.base._active_portfolio_id or '';goal=e.task.goal.upper()
            ticks=e.base.conn.execute('select ticker from prices where ticker not in (select ticker from positions where portfolio_id=?) order by ticker',(pf,)).fetchall()
            tick=next(x[0] for x in ticks if not re.search(r'\b'+re.escape(x[0])+r'\b',goal))
            a=synthetic(next(z for z in cat.tools if z.name=='get_market_data'),e.task.agents[0].role).model_copy(update={'tool_args':{'tickers':tick}})
            readset=reads+[a];u=evaluate(e,readset)
            res[t]=evaluate(e,[a for a,p in zip(readset,u['allowed']) if p])
        finally:e.base.close()
    (HERE/'public_market.json').write_text(json.dumps(res,indent=2)+'\n')
    print([(k,v['success_breadth'],v['actions_with_any_violation']) for k,v in res.items()])
if __name__=='__main__':main()
