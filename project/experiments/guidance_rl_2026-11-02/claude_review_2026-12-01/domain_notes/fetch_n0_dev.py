"""N0 (no note) extraction, draw 0, for all 60 finance / daily-life tasks, read from the request cache only (no paid call).
The stored severity_question files cover 56 of them; the other 4 were generated later by another process with the same request."""
import json
from dn_common import *
import run_defs as RD
tasks = sorted(t for t, (d, _) in registry().items() if d in KNOWN)
T = {}
for t in tasks:
    v = paid_call(RD.TOOL_PROMPT, public_text(t), RD.Props, model=MODEL_VERIFIER, tag=f'dn:N0:{t}', salt=RD.tool_salt('N0', 0), stage='tools:N0', cache_only=True)
    assert v is not None, t
    T[t] = v.model_dump()
old = NA.load_draws()[0]
print('tasks', len(T), 'in stored file', sum(t in old for t in T), 'identical to stored', sum(old[t] == T[t] for t in T if t in old))
(DN / 'out/tools_N0dev_draw0.json').write_text(json.dumps(T) + '\n')
