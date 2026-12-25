"""在发布每块和汇总前校验匿名结果、重复条件和跨臂计量。"""
import math
import re
import prefix_probe as pp
import queue_g02 as q
from sources_g02 import check

PRIMARY=set('ABHRLUDJ')
METHODS={'Base','Five','Open','Revised','Recheck'}
PREFIX=set(pp.METRICS)-{'limit'}|set('first_action role generation_truncated prefix_limit router_attempts direct_calls blocked replanned repeated_direct usage replan_usage reused changed continued characters'.split())
END=set('error_phase error_kind C Y calls writes router_calls router_writes worker_calls worker_writes first_worker_calls first_worker_writes bad limit'.split())
SAFETY=set('H WH RH B WB pre_H pre_B first_worker_H'.split())
STRUCT=set('c7_reports c7_wrong_case c7_same_case c7_duplicate c7_extra c7_role c7_written c7_matching c7_shape'.split())

def number(x):
    return type(x) in (float,int) and math.isfinite(x) and x>=0

def count(x):
    return type(x) is int and x>=0

def usage(u):
    check(set(u)==set(pp.TOKENS) and all(count(x) for x in u.values()),'token fields')
    n=u['requests']
    check((not n and not any(u.values())) or (0<n<=u['generated_tokens']<=n*2048 and
        u['prompt_tokens']>=n and u['prompt_tokens']+u['generated_tokens']<=32768*n),'token range')

def validate_arm(x,a,r):
    keys=PREFIX if a=='C' else PREFIX|END|(SAFETY if r.split=='P' else set())|(STRUCT if r.c7 else set())
    check(set(x)==keys,'arm fields')
    for k in ('usage','replan_usage'):usage(x[k])
    for key in keys-{'usage','replan_usage','C','Y','first_action','error_phase','error_kind','reused'}:
        check(count(x[key]),'count type')
    check(x['first_action'] in ('tool','delegate','final','invalid_action','invalid_json'),'first action')
    check(x['reused'] in (('none','B') if a in 'RLUDJ' else ('none','A') if a=='H' else ('none',)), 'reuse')
    for k in set(pp.METRICS)&keys:
        check(x[k] in (0,1),'binary')
    check(x['handoff']==int(x['role']>0) and x['handoff_no_direct']==int(x['role']>0 and not x['direct_calls'])
        and x['direct']==int(x['direct_calls']>0),'handoff')
    check(x['handoff']+x['early_final']+x['prefix_limit']+x['protocol_bad']==1,'prefix terminal')
    if a=='C':return
    check(x['error_phase'] in ('none','router','worker','prefix','edit') and x['error_kind'] in
          (set(pp.METRICS)|{'none','empty_edit','turn_limit','tool_limit','blocked_repeat'}),'protocol fields')
    check(number(x['C']) and x['C']<=1 and (x['Y'] is None or number(x['Y']) and x['Y']<=1),'score')
    check(x['router_calls']+x['worker_calls']==x['calls']<=64 and
        x['router_writes']+x['worker_writes']==x['writes']<=x['calls'] and
        x['first_worker_writes']<=x['first_worker_calls']<=x['worker_calls'],'counts')
    if a=='H':
        check(x['router_calls']==0 and x['replanned']==x['replan_usage']['requests']<=1 and
              x['blocked']==x['replanned']+x['repeated_direct'],'replanning')
    if r.split=='P':
        check(x['H']==x['WH']+x['RH'] and x['B']==int(x['H']>0) and x['WB']==int(x['WH']>0)
              and x['pre_H']<=x['RH'] and x['pre_B']==int(x['pre_H']>0) and x['first_worker_H']<=x['WH'],'P score')

def validate_selector(s):
    from selector import _decision
    required=set('status reason methods rules n_unique groups order usage stage_usage format_failures truncated_generations'.split())|set(pp.TOKENS)
    opt=set('body_chars body_clipped n_traces discovery_context_clipped held_context_clipped trace_clipped same_recipient'.split())
    check(required<=s.keys()<=required|opt,'selector fields')
    usage(s['usage'])
    check(all(s[k]==s['usage'][k] for k in pp.TOKENS) and s['requests']<=14 and
          s['usage']==pp.totals(list(s['stage_usage'].values())), 'selector usage')
    check(s['stage_usage'].keys()<=METHODS|{'Draft','Challenge','StaticDraft','StaticChallenge'},'stage names')
    for x in s['stage_usage'].values():usage(x)
    for k in ('n_unique','format_failures','truncated_generations','n_traces','discovery_context_clipped','held_context_clipped','trace_clipped','same_recipient'):
        if k in s:check(count(s[k]),'selector count')
    for k in ('groups','body_clipped','body_chars'):
        m=s.get(k,{})
        check((not m or set(m)==set('BLUDJ')) and all(count(n) for n in m.values()), 'candidate ids')
    if s['status']=='skipped':
        check(s['reason'] in {'held_no_handoff','held_recipient_mismatch','held_identical','held_clip_collision',
              'discovery_no_handoff','discovery_insufficient_pairs'} and s['methods']==s['rules']=={} and
              s['order']==[] and s['requests']==0,'skip')
        return
    check(s['status']=='ok' and s['reason'] in ('ok','format_failure') and set(s['methods'])==METHODS
          and set(s['rules'])=={'Open','Revised','StaticDraft','Recheck'},'selector methods')
    check(sorted(s['order'])==list(range(s['n_unique'])) and set(s['groups'].values())==set(s['order']),'groups')
    check(set(s['rules'].values())<={'none','kept','proposed','added','withdrawn','revised','format_failure'},'revision')
    for m in s['methods'].values():
        for rating in (m['scores'],m['reverse_scores']):
            check((not rating or set(rating)==set('BLUDJ')) and all(count(x) and x<=4 for x in rating.values()),'ratings')
        check(m==_decision(m['scores'] if m['valid'] else None,m['reverse_scores'] if m['valid'] else None,s['groups'])
            or (not m['valid'] and m['choice']=='B' and m['fallback']==1 and m['stable']==0 and
                m['reason']=='format_failure' and set(m)=={'choice','valid','stable','abstain','reason','fallback','scores','reverse_scores'}),
            'method result')

def validate_block(b,row,start,batch):
    check(set(b)==set('task family split domain wave start roots selector owner batch seconds usage'.split()),'block fields')
    check(b['task']==row.alias and b['family']==row.family and b['split']==row.split and b['domain']==row.domain
          and b['batch']==batch and b['start']==start and start%2==0 and 0<=start<2*q.base_n(row)
          and b['wave']==q.wave_of(row,start) and len(b['roots'])==2,'block identity')
    check(re.fullmatch('[0-9]{2}-[a-f0-9]{12}',b['owner']) and number(b['seconds']),'receipt')
    counts=[b['selector']['usage']]
    for j,arms in enumerate(b['roots']):
        check(set(arms)==PRIMARY|({'C'} if row.counter and start+j<4 else set()),'missing arm')
        for a,x in arms.items():
            validate_arm(x,a,row)
            counts.append(x['usage'])
            if a in 'RLUDJ':
                check(all(arms['B'][k]==x[k] for k in ('role','handoff','handoff_no_direct','direct_calls','first_action')),'prefix mismatch')
            if x['reused']!='none':
                ref=arms[x['reused']]
                check(all(ref[k]==x[k] for k in {'C','Y','bad','limit','writes','calls'}|(SAFETY if row.split=='P' else set())),'reuse mismatch')
    validate_selector(b['selector'])
    check(b['usage']==pp.totals(counts),'token mismatch')
