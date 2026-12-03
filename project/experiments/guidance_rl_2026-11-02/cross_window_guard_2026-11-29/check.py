"""Verify matching states, all old-window controls and reported counts."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,re
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())
def main():
    parity=read('parity.json')
    assert parity=={'plans':40,'none':160,'width2':160}
    old=read('results.json');new=read('repair_results.json')
    assert old['early/legacy_guard/none']['covered']==455
    assert old['4/legacy_guard/none']['covered']==160
    assert old['early/legacy_guard/width2']['reversed']==1
    assert new['all/public_single/none']['exact_attainable']==615
    assert new['all/env_single/none']['exact_attainable']==615
    assert new['all/env_single/none']['covered']==616
    assert new['all/public_group/none']['exact_attainable']==new['all/public_replacement/none']['exact_attainable']==616
    assert new['all/public_replacement/one_when_needed']['query_points']==13
    for row in read('complete_states.json'):
        assert sum(row['weights'])>0
    links=re.findall(r'\]\(([^)]+)\)',(HERE/'研究报告.md').read_text())
    assert all((HERE/href).is_file() for href in links)
    comparisons=read('cache_verification.json')['counts']
    assert comparisons['stored_full_state_comparisons']==29830 and comparisons['new_native_comparisons']==2464
    checked={'legacy_reproduction':parity,'public_routing_check':read('public_gate_verified.json'),'native_comparisons':comparisons,
             'fixed_cohort':616,'report_links':len(links)}
    a=HERE/'repair_states.json';b=HERE/'repair_states_cached.json'
    if a.exists():
        assert a.read_bytes()==b.read_bytes()
        checked['all_native_and_cached_outputs_exactly_equal']=sha256(b.read_bytes()).hexdigest()
    (HERE/'verification.json').write_text(json.dumps(checked,indent=1)+'\n')
if __name__=='__main__':main()
