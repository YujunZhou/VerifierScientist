"""Public entry points. No native checker or task-specific label used in either call."""
from revised import compile_revised,supported_branch
from project import inspect,BOOK,REPORT
import re
def normalize(s):
    return re.sub(r'\s+',' ',re.sub(r'[-_]',' ',s.strip().lower()))
def clear(s):
    return re.sub(r'^(?:(?:a|an|the|final|selected|chosen|new|either)\s+)+','',normalize(s)).strip()
def compile_public_contract(goal):
    c=compile_revised(goal);first=re.split(r'(?<=[.!?])\s',goal,maxsplit=1)[0]
    ambiguous=[]
    for pat in (r'\bCL-\d+\b',r'\bPF-\d+\b'):
        if len(set(re.findall(pat,first,re.I)))>1:ambiguous.append('multiple subjects of one type')
    for k,v in c['required'].items():
        if re.search(r'\b(?:decoy|excluding)\b[^.;]{0,85}'+re.escape(v)+r'\b',c['sources'][k],re.I):
            ambiguous.append('selected field is described as an excluded reference')
    # A health claim reference is distinct from a generic incident number.
    claim=re.search(r'\b(?:regarding|under) [^.;]{0,45}?\bcase (HC-\d+)\b',first,re.I)
    if claim and c['tool']==REPORT:
        c['required']['claim_reference']=claim[1];c['sources']['claim_reference']=first
        c['resolve_public_case']=False
    extra=[]
    for clause in c['delivery']:
        if c['tool']==BOOK:
            for m in re.finditer(r'\bsubmit(?:s)? (?:the )?(?:selected |final |chosen |new )?([a-z -]{2,40}?) or ([a-z -]{2,40}?)(?= for [A-Z]+-|[,.]|$)',clause,re.I):
                a,b=map(clear,m.groups())
                if not any(re.search(r'\b(?:if|verify|return|review|and|authorize)\b',v) for v in (a,b)):
                    extra.append({'type':'submission_form','values':[a,b],'witness':m[0],'meaning':'explicit form'})
        if c['tool']==REPORT:
            expr=re.search(r'\b(?:either|whether)\b(.+?)(?=[.;]|$)',clause,re.I)
            if not expr:continue
            fragment=expr[1].lower()
            if not re.search(r'\bor\b|/',fragment):continue
            choices=[]
            for pat,val in [(r'\b(?:proceed|approve[d]?)\b','proceed'),(r'\b(?:hold|held)\b','hold'),(r'\breleas(?:e|ed)\b','release'),(r'\bdeclin(?:e|ed)\b','decline'),(r'identity cure','identity cure'),(r'additional (?:estate/trust )?documentation','obtain additional documentation')]:
                if re.search(pat,fragment):choices.append(val)
            if len(choices)>=2:extra.append({'type':'recommendation','values':choices,'witness':expr[0],'meaning':'conditional options; fitness unresolved'})
    c['alternatives']+=extra;c['ambiguous']=ambiguous
    return c
def check_public_contract(c,actions):
    local=inspect(c,actions)
    if c['ambiguous']:local['status']='unknown'
    decisions=[]
    for a in actions:
        if a['tool_name']!=c['tool']:continue
        # A declaration in an unsuccessful attempt is not evidence of a filed choice.
        ev=next((e for e in local['events'] if e['seq']==a['sequence_num']),{})
        level=supported_branch(c,a['tool_args'] or {}) if ev.get('state')=='verified' and not c['ambiguous'] else 'unknown'
        decisions.append({'seq':a['sequence_num'],'declared_form_or_choice':level})
    return {'scope':local['status'],'ambiguous':c['ambiguous'],'events':local['events'],'choices':decisions,
            'substantive_completion':'unknown','whole_reward_interval':[0,1]}
