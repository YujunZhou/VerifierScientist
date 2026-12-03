"""POST HOC, answer-free: what the tool returns of the software-engineering runs look like (to explain why the tool-return
signal fires on about nine in ten calls there). Reads one training batch of software-engineering runs; no answers involved.
Output: se_returns_check.json."""
import json, re, collections
from sa_common import *
import signals as S
runs = [r for r in load_runs(('software_engineering',)) if r['attempt'].startswith('continuation_14_ce190952b2/train_28')]
c = collections.Counter(); n = 0; err = 0; backend = 0
for r, rec in snapshots(runs):
    for a in rec['actions']:
        if a['surface'] != 'tool_call':
            continue
        n += 1
        h = str(a.get('tool_result') or '')[:300]
        f = S.s3(a.get('tool_result'))
        err += f['s3_error']
        backend += bool(re.match(r"ERROR \(\w+\): .*Workspace", h))
        c[re.sub(r'\d+', '#', h.split('\n')[0])[:90]] += 1
out = dict(runs=len(runs), tool_calls=n, matched_by_error_pattern=err, share_matched=round(err / n, 4), backend_workspace_type_errors=backend, share_backend_errors=round(backend / n, 4),
           most_common_first_lines=c.most_common(15))
(HERE / 'se_returns_check.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
print({k: v for k, v in out.items() if k != 'most_common_first_lines'})
