"""Compile a cached local contract from the public goal string only."""
from pathlib import Path
import re,json,sys
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'public_order_shift_2026-11-29'
sys.path.insert(0,str(OLD))
from io_local import manifest,task_paths
import yaml
def read(name):return json.loads((ROOT/name).read_text())
def save(name,obj):(ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
def codes(text,pat):return sorted(set(re.findall(r'(?<![\w-])('+pat+r')(?![\w-])',text,re.I)))
def single(items):return items[0].upper() if len(items)==1 else None
BASE={'customer_id':r'DL-CUST-\d+','request_id':r'DL-\d+','client_id':r'CL-\d+','portfolio_id':r'PF-\d+'}
OPER=r'\b(?:fil(?:e|es|ing)|submit(?:s|ted|ting)?|lodg(?:e|es))\b'
FORM=r'\b(?:report|memo|incident record|booking|reservation|request|intake|application)\b'
CASE=r'\b(?:incident|case|claim)\b'
def compile_goal(raw,mode):
    text=re.split(r'\n\s*(?:Relevant document evidence|(?:Relevant|Provided) documents|[-*] [^:\n]{1,85}:)',raw,maxsplit=1,flags=re.I)[0]
    text=' '.join(text.split());chunks=re.split(r'(?<!\S)(?=\d{1,2}\.\s)',text)
    # Isolate numbered requirements even when the introductory paragraph mentions filing.
    segments=[x.strip() for x in chunks if x.strip()]
    clauses=[x for x in segments if re.search(r'(?<!policy )'+OPER+r'[^.;]{0,85}?'+FORM,x,re.I)]
    main=segments[0];daily=bool(codes(main,BASE['request_id']));target={};provenance={}
    if clauses:
        for k in (['customer_id','request_id'] if daily else ['client_id']):
            val=single(codes(main,BASE[k]))
            if val:target[k]=val;provenance[k]=main
        for k,pat in BASE.items():
            if k in target:continue
            val=single(codes(' '.join(clauses),pat))
            if val:target[k]=val;provenance[k]=' '.join(clauses)
    refs={}
    for source in (clauses if mode=='direct' else clauses+[main]+[x for x in segments if re.search(r'(all work limited to|keep.{0,25}scope.{0,18}only)',x,re.I)]):
        for pattern,field in [(r'(?:under (?:request|alert)|regarding request|(?:under|for) case|case (?:id|reference))\s+([A-Z]{2,}(?:-[A-Z0-9]+)+)','case_id'),(r'(?:policy file|policy id)\s+(POL-[A-Z0-9-]+)','policy_id'),(r'(?:loan account|loan id)\s+(LN-[A-Z0-9-]+)','loan_id')]:
            for m in re.finditer(pattern,source,flags=re.I):
                refs.setdefault(field,{})[m[1].upper()]=source
    for k,vals in refs.items():
        if clauses and len(vals)==1:target[k]=next(iter(vals));provenance[k]=next(iter(vals.values()))
    relational=bool(not daily and clauses and any(re.search(r'\b(?:incident|case|claim)\b',cl,re.I) for cl in clauses) and not target.get('case_id'))
    alternatives=[]
    for seg in segments:
        for patt,branches,scope in [
            (r'repair or replacement(?:-service)?',['repair','replacement'],'service_kind'),
            (r'(?:proceed/hold|proceed or (?:be )?held|may proceed, must be held)',['proceed','hold'],'recommendation'),
            (r'(?:approval or partial denial|approve or (?:partially )?deny)',['approve','partial denial'],'recommendation'),
            (r'(?:remain escalated or be released|hold or may be cleared)',['escalate','release'],'recommendation')]:
            if re.search(patt,seg,re.I):
                alternatives.append(dict(type=scope,values=branches,witness=seg,meaning='conditional options; fitness unresolved'))
    return {'mode':mode,'tool':('submit_service_request' if daily else 'submit_compliance_report') if clauses else None,'delivery':clauses,'required':target,'sources':provenance,'resolve_public_case':relational,'alternatives':alternatives,'numbered_steps':len([s for s in segments if re.match(r'\d+\.',s)]),'unresolved':'content, conditional eligibility, outcome and unparsed requirements'}
def main(group):
    d={}
    for t in sorted({r['task'] for r in manifest(group)}):
        raw=yaml.safe_load(task_paths()[t].read_text())['goal']
        d[t]={m:compile_goal(raw,m) for m in ('direct','inherited')}
    save('contracts_'+group+'.json',d)
if __name__=='__main__':main(sys.argv[1])
