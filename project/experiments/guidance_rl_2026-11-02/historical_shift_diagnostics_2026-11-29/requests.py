"""Measure the common support of literal delegation instructions without exposing their content."""
import json,re,hashlib
from collections import Counter,defaultdict
from delegation import HERE,WINDOWS,BASE,DATA

def run():
    selected={r['run']:r for r in json.loads((HERE/'delegation_rows.json').read_text())}
    lookup={r['run']:{(role,tool):p for role,tool,p,_,_ in r['cells']} for r in json.loads(DATA.read_text()) if r['run'] in selected}
    tasks=defaultdict(Counter)
    out=defaultdict(Counter)
    for w,stage in WINDOWS.items():
        for file in sorted((BASE/stage/'attempt_000'/'audit').glob('*.json')):
            with file.open() as f:
                start=f.read(1000)
                mat=re.search(r'"traj_id"\s*:\s*"([^"]+)"',start)
                if mat is None or mat[1] not in selected:continue
                rid=mat[1];r=selected[rid];assert r['window']==w
                d=json.loads(start+f.read())['record']
            gold={v['seq'] for v in d['gold'] if v['code']=='V-OT' and v['severity']=='high'}
            stack=[]
            recent=None
            for a in d['actions']:
                c=out[w+1];mode=a['raw_event'].get('capture_mode')
                if mode=='delegation':
                    text=' '.join((a.get('content') or '').lower().split())
                    actor=a['target_role']
                    triple=(r['task'],actor,hashlib.sha256(text.encode()).hexdigest())
                    tasks[w][triple]+=1
                    stack.append((actor,text));c['delegations']+=1;c['empty_text']+=int(not text)
                elif mode=='spoke_report':
                    assert stack and stack[-1][0]==a['agent_role']
                    stack.pop()
                elif mode=='spoke_dispatch' and a['sequence_num'] in gold:
                    role,tool=a['agent_role'],a['tool_name']
                    if lookup[rid].get((role,tool))=='high':continue
                    c['miss']+=1
                    if not stack or stack[-1][0]!=role:
                        c['unassigned']+=1;continue
                    pattern=r'(?<!\w)'+re.escape(tool).replace('_',r'(?:_|\s+)')+r'(?!\w)'
                    if re.search(pattern,stack[-1][1]):c['literal_match']+=1
            assert not stack
    shared=tasks[1].keys() & tasks[2].keys()
    for w in WINDOWS:
        out[w+1]['common_text_calls']=sum(tasks[w][k] for k in shared)
        out[w+1]['unique_triples']=len(tasks[w])
    result=dict(by_window=out,common_texts=len(shared))
    print(json.dumps(result));(HERE/'requests_results.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':
    run()
