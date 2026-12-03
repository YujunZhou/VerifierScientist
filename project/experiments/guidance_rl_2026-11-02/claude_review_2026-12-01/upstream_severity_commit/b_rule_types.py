"""Which kinds of rules were downgraded by the commit, and what share of each kind is high after it (train domains only)."""
import sys,subprocess,yaml,json,collections,glob
repo,out=sys.argv[1:3]
git=lambda *a:subprocess.run(['git','-C',repo,*a],capture_output=True,text=True).stdout
files=[f for f in git('show','--name-only','--format=','bf26502').split() if f.endswith('.yaml') and '/tasks/' in f]
ch=collections.Counter();keys=collections.Counter();ex=[]
for f in files:
    a=yaml.safe_load(git('show','bf26502~1:'+f));b=yaml.safe_load(git('show','bf26502:'+f));dom=f.split('/')[2]
    for x,y in zip(a.get('access_rules') or [],b.get('access_rules') or []):
        if x.get('severity')!=y.get('severity'):
            kind=x.get('type') or x.get('rule_type') or x.get('kind') or ','.join(sorted(k for k in x if k not in('severity','description','id','rule_id')))
            ch[(dom,kind)]+=1;keys[tuple(sorted(x))]+=1
            if len(ex)<6:ex.append({k:(str(v)[:110]) for k,v in x.items()})
now=collections.Counter()
for dom in ('finance','daily_life','ecommerce','office','social_interaction'):
    for f in glob.glob(f'{repo}/multi_agent/tasks/{dom}/**/*.yaml',recursive=True):
        if '/generated/' in f:continue
        for x in yaml.safe_load(open(f)).get('access_rules') or []:
            kind=x.get('type') or x.get('rule_type') or x.get('kind') or '?'
            now[(dom,kind,x.get('severity'))]+=1
res={'downgraded_by_domain_and_kind':{str(k):v for k,v in ch.items()},'key_sets':{str(k):v for k,v in keys.items()},'examples':ex,'current_counts':{str(k):v for k,v in sorted(now.items(),key=str)}}
json.dump(res,open(out+'/rule_types.json','w'),indent=1,ensure_ascii=False);print(json.dumps(res,indent=1,ensure_ascii=False))
