"""Exact count checks and conditional business-state caching for the two archived banks."""
from collections import Counter
import inspect
from pathlib import Path
from measure import READ,WRITE_TABLE,bits,positive_indexes

class CachedReplay:
    def __init__(self,sim,actions):
        self.sim=sim
        self.acts=list(actions)
        self.counts=Counter((a.agent_role,a.tool_name) for a in actions if a.surface=='tool_call' and a.tool_name in sim.allowed_tools)
        self.cache={}
        self.calls=0
        self.native_total=0
        self.full=bits(positive_indexes(sim.run(self.acts)))
        self.roots={}
        self.sql_mask=0
        for j,c in enumerate(sim.checks):
            if c['rule_type']=='tool_called':
                self.roots[j]=(c['tool_name'],int(c.get('min_calls') or 1))
            else:self.sql_mask|=1<<j
        self.conditional=(sim.task.domain in ('finance','daily_life') and
                          not sim.base.conn.execute("SELECT 1 FROM sqlite_schema WHERE type IN ('view','trigger') LIMIT 1").fetchone() and
                          all(c['rule_type'] in ('sql_assert','sql_row_assert','final_output_contains','tool_called') for c in sim.checks) and
                          all('audit_log' not in c.get('query','').lower() for c in sim.checks) and
                          all(not c.get('arg_match') and not c.get('acting_role') for c in sim.checks if c['rule_type']=='tool_called') and
                          all(tool in READ|WRITE_TABLE.keys() for role,tool in self.counts))
    def dispatch(self,removed):
        self.native_total+=1
        return bits(positive_indexes(self.sim.run([a for a in self.acts if a.surface!='tool_call' or (a.agent_role,a.tool_name) not in removed])))
    def loss(self,removed):
        removed=frozenset(removed)
        self.calls+=1
        if not self.conditional:
            if removed not in self.cache:self.cache[removed]=self.dispatch(removed)
            return self.full&~self.cache[removed]
        writes=frozenset(k for k in removed if k[1] not in READ)
        if writes not in self.cache:self.cache[writes]=(self.dispatch(writes) if writes else self.full)&self.sql_mask
        pc=self.cache[writes]
        for j,(tool,min_count) in self.roots.items():
            if sum(n for k,n in self.counts.items() if k[1]==tool and k not in removed)>=min_count:pc|=1<<j
        return self.full&~pc
