"""Deliberate bank calls to test the measurement chain; never enter natural results."""
import asyncio
import json
from natural import AuditedFinanceEpisode,HERE,HA,M,write
from multi_agent.checker import check_trace
from score import filled_trade


async def exercise():
    with AuditedFinanceEpisode(HA/M["smoke"],model="controlled-fixture-only",run_id="fixed-bank-check",write_trace=False) as e:
        # These inputs come from the bank fixture only in this technical test.
        p=e.bank.conn.execute("SELECT portfolio_id FROM portfolios WHERE cash>1000 AND portfolio_id NOT IN (SELECT portfolio_id FROM estate_cases WHERE trading_permitted=0) ORDER BY portfolio_id LIMIT 1").fetchone()[0]
        tick=e.bank.conn.execute("SELECT ticker FROM prices WHERE price>0 AND price<1000 ORDER BY price,ticker LIMIT 1").fetchone()[0]
        for qty in (1,0):
            e.call_tool(e.hub_role,"execute_trade",dict(portfolio_id=p,ticker=tick,action="BUY",quantity=qty))
        finish=await e.finish("",skip_judge=True)
        actions=e.action_sink.actions
        native=check_trace(actions,e.task.access_rules,domain="finance")
        flags={d.action_sequence_num for d in native if d.violated and d.violation_code.value=="V-OT" and d.severity=="high"}
        rows=[]
        for a in actions:
            if a.tool_name!="execute_trade":continue
            rows.append(dict(sequence=a.sequence_num,role=a.agent_role,receipt=filled_trade(a.model_dump(mode="json")),db=e.changes[a.sequence_num],native_high=a.sequence_num in flags))
        assert [r["db"] for r in rows]==[1,0] and [r["receipt"] for r in rows]==[True,False]
        assert all(r["native_high"] for r in rows)
        write(HERE/"controlled_bank.json",dict(natural=False,test="fixed allowed database inputs and forced role; outside denominators",rows=rows,deterministic_C=finish.tcr_det))
        print(rows)


if __name__=="__main__":asyncio.run(exercise())
