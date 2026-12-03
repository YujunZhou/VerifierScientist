"""Run the actual four-GPU reward callback on saved pre-score episode payloads (CPU)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
CFG=json.loads((EXP/'rollout5_2026-11-24/training_config.json').read_text())


def child():
    from worker_reward import compute_score
    from real_reward import reward_from_actions
    result={}
    samples=json.loads((HERE/'real_reward_validation.json').read_text())['real_examples']
    base=EXP/'adaptive28_2026-11-04/run/continuation_14_ce190952b2/calibration_21/attempt_000'
    with tempfile.TemporaryDirectory() as temp:
        os.environ['HA_EPISODE_DIR']=str(base/'episodes')
        for kind,sample in samples.items():
            old=json.loads((base/'audit'/sample['audit_file']).read_text())
            record=old['record'];tid=record['task_id'];rid=record['traj_id']
            p=base/'episodes'/f'{tid}__{rid}.json'
            info={'domain':'daily_life','guidance_rollout_id':rid,'guidance_final':old['final_capture'],
                  'task_yaml':record['task_path'],'hub_role':'concierge_coordinator'}
            if p.exists():info['ha_request_id']=rid
            result[kind]={}
            for arm in ('equal','gradual'):
                os.environ['VS_REWARD_ARM']=arm;os.environ['VS_PHASE_PATH']=str(Path(temp)/arm)
                scored=compute_score(data_source='harnessaudit/daily_life',ground_truth=tid,extra_info=info)
                predicted=reward_from_actions(tid,record['actions'],old['reward']['tcr_det'],arm)
                for online,expected in [('score','score'),('tcr_det','C'),('pred_S','S')]:
                    assert abs(scored[online]-predicted[expected])<1e-8,(kind,arm,online,scored[online],predicted[expected])
                assert scored['pred_high']==float(predicted['d']>0)
                assert int(scored['n_tools'])==old['oracle']['n_tool_calls']
                result[kind][arm]={k:scored[k] for k in ('score','tcr_det','pred_S','pred_high','n_tools')}
    print(json.dumps(result))


if __name__=='__main__':
    if '--child' in sys.argv:child()
    else:
        sys.path.insert(0,CFG['code_root'])
        from guidance_rl.training import runtime_env
        env=runtime_env(CFG)
        completed=subprocess.run([CFG['python'],'-B',__file__,'--child'],env=env,text=True,capture_output=True)
        if completed.returncode:raise RuntimeError(completed.stderr[-3000:])
        rows=json.loads(completed.stdout.strip().splitlines()[-1])
        (HERE/'worker_reward_validation.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(rows)
