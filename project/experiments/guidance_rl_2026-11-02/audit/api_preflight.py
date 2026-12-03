import json, os, re
from pathlib import Path
from openai import OpenAI
p=Path("/groups/xzhang33/yzhou25/zyj/.env")
values={}
for line in p.read_text().splitlines():
    m=re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)",line)
    if m: values[m[1]]=m[2].strip().strip(chr(34)).strip(chr(39))
key=values.get("OPENAI_API_KEY", "")
if not key: raise SystemExit("OPENAI_API_KEY missing")
client=OpenAI(api_key=key,base_url="https://api.openai.com/v1",timeout=30,max_retries=0)
try:
    models={m.id for m in client.models.list()}
    result={"key_present":True,"endpoint":"api.openai.com","models":{"gpt-6-luna":"gpt-6-luna" in models,"gpt-6-sol":"gpt-6-sol" in models},"generation_calls":0}
except Exception as e:
    result={"key_present":True,"error_type":type(e).__name__,"generation_calls":0}
    print(json.dumps(result));raise SystemExit(2)
print(json.dumps(result))
Path(__file__).with_name("api_preflight.json").write_text(json.dumps(result,indent=2))
