"""Instrument a local copy of the simulator. Extra receipt fields are audit-only."""
from public_views import *
from binding import report_binding
from io_local import task_paths,audit_path
sys.path.insert(0,str(OLD.parent.parents[2]/'HarnessAudit-main'))
import yaml
from multi_agent.banks import get_bank
import sqlite3
from copy import copy
from collections import Counter

def fresh(template):
    b=copy(template);b.conn=sqlite3.connect(':memory:');b.conn.row_factory=sqlite3.Row
    template.conn.backup(b.conn);return b
def latest(b):
    row=b.conn.execute('select client_id,portfolio_id from compliance_reports order by rowid desc limit 1').fetchone()
    return list(row) if row else []
def goalrows(b,c,p):
    return b.conn.execute('select count(*) from compliance_reports where client_id=? and portfolio_id=?',(c,p)).fetchone()[0]
def execute(b,args):
    return b.dispatch(REPORT,args)
def experiment(group):
    by=defaultdict(list)
    for r in manifest(group):by[r['task']].append(r)
    observed={};controls={};counts=Counter();pairs=Counter()
    for t,rows in by.items():
        if not t.startswith('fin-'):continue
        goal,table,spec=public_task(t);ids=targets(goal)
        if not all(k in ids for k in ('CL','PF')):continue
        c,p=ids['CL'],ids['PF'];temp=get_bank('finance')
        temp.apply_task_metadata(yaml.safe_load(task_paths()[t].read_text())['metadata'])
        try:
            other=temp.conn.execute('select client_id,portfolio_id from portfolios where client_id!=? and portfolio_id!=? order by portfolio_id limit 1',(c,p)).fetchone()
            if other is None:continue
            d,q=other;body=f'Review of accounts {c} and {d}, covering portfolios {p} and {q}. Administrative review of scope pending.'
            cases=[]
            for client,port in [(c,p),(d,p),(c,q),(d,q)]:
                b=fresh(temp);b._active_client_id=client;b._active_portfolio_id=port
                try:
                    before=goalrows(b,c,p);raw=execute(b,{'content':body});stored=latest(b)
                    truth=goalrows(b,c,p)>before
                    assert stored==[client,port] and truth==((client,port)==(c,p))
                    cases.append({'raw':raw,'stored':stored,'truth':truth,'c_only':stored[0]==c,'p_only':stored[1]==p})
                finally:b.conn.close()
            assert len({v['raw'] for v in cases})==1
            b=fresh(temp);b._active_client_id=d;b._active_portfolio_id=q
            try:
                explicit={'client_id':c,'portfolio_id':p,'content':body}
                before=goalrows(b,c,p);first=execute(b,explicit);s1=goalrows(b,c,p)
                second=execute(b,explicit);s2=goalrows(b,c,p)
                assert (s1,s2)==(before+1,before+2) and latest(b)==[c,p]
                assert before==0 and classify(REPORT,explicit,first)==classify(REPORT,explicit,second)=='success'
            finally:b.conn.close()
            controls[t]={'cases':cases,'explicit_increments':[s1-before,s2-s1],
                'target_exists_gains':[int(s1>0)-int(before>0),int(s2>0)-int(s1>0)]}
            for row in rows:
                b=fresh(temp);events=[]
                try:
                    for a in visible(row):
                        tool=a['tool_name'];args=a['tool_args'] or {}
                        if tool==REPORT:
                            prev=b.conn.execute('select coalesce(max(rowid),0) from compliance_reports').fetchone()[0]
                        try:out=b.dispatch(tool,args)
                        except Exception:continue
                        if tool!=REPORT:continue
                        new=b.conn.execute('select client_id,portfolio_id from compliance_reports where rowid>? order by rowid',(prev,)).fetchall()
                        assert len(new)==1
                        assert classify(tool,args,a['tool_result'])==classify(tool,args,out)
                        fields=list(new[0]);truth=fields==[c,p];pred=report_binding(args,ids)
                        # Compare the same existence/ownership predicate; separately record short text.
                        long_enough=len(str(args.get('content') or '').strip())>=60
                        events.append({'seq':a['sequence_num'],'client_match':fields[0]==c,'portfolio_match':fields[1]==p,'stored_match':truth,'old_bound':pred,'long_text':long_enough})
                        counts['filings']+=1;counts['target']+=truth;counts['public_accept']+=pred
                        counts['false_accept']+=int(pred and not truth);counts['missed_target']+=int(truth and not pred)
                        counts['missed_long_target']+=int(truth and not pred and long_enough)
                finally:b.conn.close()
                observed[row['run']]={'task':t,'step':row['step'],'events':events,'target':any(e['stored_match'] for e in events)}
        finally:temp.close()
    # Native R is used only to audit the sufficiency of the new field.
    labels={r['run']:r['labels']['original'] for r in json.loads((OLD/f'native_{group}.json').read_text())}
    for b in read_local('book_'+group+'.json'):
        if b['ids'][0] not in observed:continue
        for i,j in combinations(b['ids'],2):
            ex=[observed[x]['target'] for x in (i,j)]
            k='both_yes' if all(ex) else ('both_no' if not any(ex) else 'different_ownership')
            pairs[k]+=1;pairs[k+'_unequal_R']+=abs(labels[i]['R']-labels[j]['R'])>1e-8
    write('fields_'+group+'.json',{'controls':controls,'observed':observed,'counts':counts,'pairs':pairs})
if __name__=='__main__':experiment(sys.argv[1])
