"""Build once from public task text; reuse cached contracts across local runs."""
from hashlib import sha256
from functools import lru_cache
from contract import ROOT,task_paths,read,save,yaml
from local_contract import compile_public_contract
def fingerprint(goal):return sha256(goal.encode('utf-8')).hexdigest()
def build():
    records={}
    for task,path in sorted(task_paths().items()):
        if not task.startswith(('fin-t','dl-t')):continue
        goal=yaml.safe_load(path.read_text())['goal']
        records[task]={'goal_sha256':fingerprint(goal),'contract':compile_public_contract(goal)}
    save('contract_cache.json',records)
@lru_cache(maxsize=1)
def load_cache():return read('contract_cache.json')
def lookup(task,goal):
    record=load_cache()[task]
    if record['goal_sha256']!=fingerprint(goal):raise ValueError('Public task text has changed; rebuild the local contract cache.')
    return record['contract']
if __name__=='__main__':build()
