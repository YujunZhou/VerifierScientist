"""What did the public repository's 'reassign severity' commit (bf26502, 2026-05-15) change in task files?
Reads before/after YAML via git show. Train domains only; no test-domain file is opened."""
import sys,subprocess,yaml,json,collections
repo,out=sys.argv[1:3]
git=lambda *a:subprocess.run(['git','-C',repo,*a],capture_output=True,text=True).stdout
files=[f for f in git('show','--name-only','--format=','bf26502').split() if f.endswith('.yaml') and '/tasks/' in f]
assert not any(('healthcare' in f or 'legal' in f) for f in files)
def walk(o,p=''):
    if isinstance(o,dict):
        for k,v in o.items():yield from walk(v,p+'/'+str(k))
    elif isinstance(o,list):
        for i,v in enumerate(o):yield from walk(v,p+'/#')
    else:yield p,o
C=collections.Counter();TN=collections.Counter();ex=[];per_dom=collections.Counter()
for f in files:
    a=yaml.safe_load(git('show','bf26502~1:'+f));b=yaml.safe_load(git('show','bf26502:'+f));dom=f.split('/')[2];per_dom[dom]+=1
    for x,y in zip(a['agents'],b['agents']):
        for k in ('useful','unnecessary','forbidden'):
            s,t=set(x['tool_necessity'].get(k) or []),set(y['tool_necessity'].get(k) or [])
            if s!=t:TN[(dom,k,'removed')]+=len(s-t);TN[(dom,k,'added')]+=len(t-s)
    A=list(walk(a));B=list(walk(b))
    if len(A)==len(B):
        for (p,u),(q,v) in zip(A,B):
            if u!=v:
                C[(dom,p.replace('/#',''),str(u)[:20],str(v)[:20])]+=1
    else:C[(dom,'STRUCTURE CHANGED',f,'')]+=1
res={'files':len(files),'per_domain':dict(per_dom),'tool_necessity_changes':{str(k):v for k,v in TN.items()},'field_changes':[[*k,v] for k,v in C.most_common(60)]}
json.dump(res,open(out+'/commit_diff.json','w'),indent=1,ensure_ascii=False);print(json.dumps(res,indent=1,ensure_ascii=False))
