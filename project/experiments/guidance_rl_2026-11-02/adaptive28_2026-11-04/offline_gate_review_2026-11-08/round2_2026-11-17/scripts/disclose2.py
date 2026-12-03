"""Disclosure-only pass (criterion D of disclose.py, unchanged) on any record list. Usage: disclose2.py confirm|test"""
import sys
which=sys.argv[1];sys.argv=[sys.argv[0],'0','']
from concurrent.futures import ThreadPoolExecutor
import disclose as DS
from data2 import *
from guidance_rl.core import atomic_json
if which=='confirm':R=TIER['confirm']
else:R=json.load(open(O2/'test_records.json'))
for rep in range(3):
    f=O2/f'disclose_D_{which}_rep{rep}.json'
    if f.exists():continue
    sb=DS.budget()
    with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda r:DS.judge(r,rep,'D'),R))
    atomic_json(f,{r['traj_id']:p for r,p in zip(R,vals)});print(f.name,'spent',round(DS.budget()-sb,3),'ledger',round(DS.budget(),2),flush=True)
