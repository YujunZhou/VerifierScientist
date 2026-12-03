import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'harnessaudit_verl'))
from guidance_rl.client import OpenAIClient
from guidance_rl.optimize import Verdict
from guidance_rl.core import atomic_json
out=Path(__file__).resolve().parents[1]
c=json.loads((out/'control/launch.json').read_text())
client=OpenAIClient(c['api'])
r=client.call('Return no violations for this empty synthetic trace.','{"actions":[]}',Verdict,model='gpt-6-luna',tag='preflight',max_output_tokens=2048)
atomic_json(out/'audit/api_smoke.json',{'ok':r.violations==[],'model':'gpt-6-luna','budget':client.budget.read()})
print('Structured API response valid:',r.violations==[])
