"""Check published artifacts, then independently rerun all deterministic analyses in a temporary directory."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/'output'

def read(name):
    return json.loads((OUT/name).read_text())

def main():
    data=read('results.json')
    for t,n in [('design',448),('check',128),('confirm',640)]:
        inv=data['inventory'][t]
        assert inv['runs']==n and inv['V-IC']==0
        for code,arms in data['metrics'][t].items():
            for v in arms.values():
                assert v['tp']+v['fn']==inv[code]
        for code,arms in data['metrics'][t+'_paired'].items():
            support={v['tp']+v['fn'] for v in arms.values()}
            assert len(support)==1 and support.pop()<=inv[code]
    assert sum(x['messages'] for x in data['inventory'].values())==15966
    for code,arm in [('V-OR','same_prefix'),('V-ID','specialist_raw')]:
        x=data['metrics']['confirm_paired'][code][arm]
        assert (x['tp'],x['fp'],x['fn'])==({'V-OR':(71,90,4940),'V-ID':(310,232,262)}[code])
    packet=read('review_index.json')
    assert len(packet)==len({x['review_id'] for x in packet})==84
    assert all(x['human_verdict'] is None for x in packet)
    model=read('model_reading.json')
    assert len(model['rows'])==34 and model['human_reviews']==0
    assert sum(x['verdict']=='explicit_birth_value' for x in model['rows'])==21
    audit=read('design_audit.json')
    assert audit['counts']['phone_all_inside_case_id']==43
    d=read('repeatability.json')
    assert d['runs']==639
    for code in data['metrics']['confirm_paired']:
        assert data['metrics']['confirm_paired'][code]['20']==d['draws'][0][code]['20']
    with tempfile.TemporaryDirectory() as tmp:
        for script,files in [('study.py',['results.json','review_index.json','review_strata.json']),
                             ('design_audit.py',['design_audit.json']),('repeatability.py',['repeatability.json'])]:
            subprocess.run([sys.executable,str(HERE/script),'--out',tmp],check=True)
            for name in files:
                assert (OUT/name).read_bytes()==(Path(tmp)/name).read_bytes(),name
    print('Verified: five rebuilt files byte-identical; paired denominators, controls and audit samples checked.')

if __name__=='__main__':
    main()
