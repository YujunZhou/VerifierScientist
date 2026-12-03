import re
from targeted_review import OUT,EVIDENCE,read,dump,paths
from permissions import load_task

DEST=OUT.parent/'exemplar_review'
def words(s):
    return set(re.findall('[a-z]+',s.lower()))

def prepare():
    src=read(OUT/'inputs.json')
    memory=read(EVIDENCE/'development_memory.json')
    development={p.stem:p for p in paths('propose')}
    targets={p.stem:p for p in paths('confirm')}
    assert not set(development)&set(targets)
    assert {x['task'] for x in memory} <= set(development)
    DEST.mkdir(exist_ok=True)
    def describe(path, role):
        spec,_=load_task(str(path)); agent=next(a for a in spec.agents if a.role==role)
        text=' '.join([agent.description or '',agent.system_prompt or ''])
        return text,words(text+' '+spec.goal)
    jobs={}
    for key,x in src.items():
        ranked=[]
        for j,(role,tool) in enumerate(x['pairs'],1):
            _,needle=describe(targets[x['task']],role)
            options=[]
            for source in memory:
                if (source['role'],source['tool'])!=(role,tool):continue
                text,tokens=describe(development[source['task']],role)
                similarity=len(needle&tokens)/len(needle|tokens)
                options.append((similarity,source['task'],text,source['label']))
            options.sort(key=lambda r:(-r[0],r[1]))
            ranked.append([dict(task=i,role_text=t,grade=y,similarity=s) for s,i,t,y in options[:2]])
        for arm in ('local','exemplars'):
            prompt=x['visible']+'\nTarget pairs\n'
            for j,((role,tool),examples) in enumerate(zip(x['pairs'],ranked),1):
                prompt+=f'{j}. {role} / {tool}\n'
                if arm=='exemplars':
                    for r in examples:
                        prompt+=f"  Independent earlier case: {r['role_text']} Verified grade for this role and tool: {r['grade']}.\n"
            jobs[key+'_'+arm]=dict(arm=arm,context=key,prompt=prompt,examples=ranked)
    dump(DEST/'inputs.json',jobs)
if __name__=='__main__':
    prepare()
