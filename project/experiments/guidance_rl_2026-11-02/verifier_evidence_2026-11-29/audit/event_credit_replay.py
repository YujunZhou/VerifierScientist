"""Re-run the recorded event-credit fallback without producing non-audit artifacts."""
from collections import Counter
from pathlib import Path
import hashlib,json,sys
import numpy as np
OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path.insert(0,str(BASE))
from recompute import same
import event_credit as ec
import completion as cm
def read(f):return json.loads(f.read_text())
def main():
    groups={}
    for g in ('confirm','select','propose'):
        rows,summary=ec.process(g)
        same(rows,read(BASE/f'event_credit_{g}_rows.json'))
        same(summary,read(BASE/f'event_credit_{g}.json'))
        # Cross-check against the earlier, separately recorded deletion of native high events.
        prior={(r['task'],r['run']):r for r in read(BASE.parent/f'credit_identifiability_2026-11-29/runs_{g}.json')}
        for r in rows:
            p=prior[r['task'],r['run']]
            assert np.isclose(r['oracle_loss'],p.get('high_credit_weight',0))
        stats=summary['arms']; env=stats['table/environment']
        groups[g]=dict(verified_rows=len(rows),identical_to_prior_native_delta=len(rows),table_environment=env,
            predicted_judge_environment=stats['judge/environment'],strict_no_C=stats['table/public_uncapped'])
        print(g,len(rows),flush=True)
    files=[BASE/f for f in ('event_credit.py','cheap_c.py','completion.py','future_credit.py')]
    out=dict(hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},results=groups)
    (OUT/'event_credit_replay.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
