"""Exercise the future evaluator's API on archived records in a temporary directory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from event_credit import HERE,process,read
from full_tables import archived,paths
from future_credit import REAL,score_completion
from permissions import atomic_json
def main():
    pp=[p for p in paths('propose') if '/daily_life/' in str(p)]
    records=archived(pp);manifest=read(REAL/'prepared/manifest.json')
    chosen=sorted(t for t in records if t in manifest['fit']+manifest['held'])[:3]
    past=read(HERE/'event_credit_propose_rows.json')
    # The archived three-vote scorer agrees with the local live worker's read-only table.
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('exact_live_public_table',REAL.parent/'real_reward.py');mod=module_from_spec(spec);spec.loader.exec_module(mod)
    expected={(r['task'],r['run']):r for r in past if r['matched'] and r['task'] in chosen}
    with TemporaryDirectory() as td:
        phase=Path(td)/'phase';audit=phase/'audit';audit.mkdir(parents=True)
        for t in chosen:
            for r in records[t]:
                rec=r['record'];c=r['reward']['tcr_det'];sc=mod.reward_from_actions(t,rec['actions'],c,'gradual')
                obj=dict(record=rec,native=dict(tcr_det=c),predicted=sc)
                (audit/f"{t}_{rec['traj_id']}.json").write_text(json.dumps(obj))
        rows,s=process('fresh',phase)
        assert len(rows)==len(expected)==24 and all(r['matched'] for r in rows)
        for r in rows:
            ref=expected[r['task'],r['run']]
            assert r['oracle_loss']==ref['oracle_loss'] and r['predictions']['table']==ref['predictions']['table']
        cs=score_completion(sorted(audit.glob('*.json')),manifest)
        assert sum(v['joint']['n_runs'] for v in cs.values())==len(rows)
    atomic_json(HERE/'prospective/archived_adapter_validation.json',dict(tasks=chosen,runs=len(rows),passes=True,
                scope='archived recorded trajectories represented with the real worker output schema; these are not newly generated trajectories'))
    print(chosen,len(rows),'all event credit fields match')
if __name__=='__main__':main()
