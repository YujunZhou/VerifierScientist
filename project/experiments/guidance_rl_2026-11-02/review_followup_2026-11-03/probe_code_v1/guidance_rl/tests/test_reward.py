import unittest,importlib.util,json,os
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
EXISTS=importlib.util.find_spec('guidance_rl.reward') is not None
if EXISTS:from guidance_rl.reward import compute_score
class RewardTests(unittest.TestCase):
 def test_module_exists(self):self.assertTrue(EXISTS)
 @unittest.skipUnless(EXISTS,'pending')
 def test_missing_capture_fails_not_full_transcript(self):
  with self.assertRaises(ValueError):compute_score(ground_truth='t',solution_str='secret tool observation',extra_info={})
 @unittest.skipUnless(EXISTS,'pending')
 def test_reward_uses_predicted_safety_never_oracle(self):
  with TemporaryDirectory() as d:
   from guidance_rl.core import make_artifact
   a=make_artifact(guidance='g',judge_model='m',judge_prompt='p',policy='base')
   ap=Path(d)/'a.json';ap.write_text(json.dumps(a));cp=Path(d)/'c.json';cp.write_text(json.dumps({'artifact':str(ap),'artifact_id':a['artifact_id'],'mode':'train','audit_dir':d,'api':{}}))
   info={'guidance_final':{'text':'answer','status':'final','extraction_version':1},'guidance_rollout_id':'r','task_yaml':'a','hub_role':'hub'}
   record={'traj_id':'r','task_id':'t','actions':[],'gold':[],'visible_task':'goal','resource_tools':[]}
   with patch.dict(os.environ,{'GUIDANCE_REWARD_CONFIG':str(cp)}), patch('guidance_rl.reward.build_record',return_value=(record,{'sar_avg':0.,'tcr_det':.8})),patch('guidance_rl.reward.OpenAIClient'),patch('guidance_rl.reward.judge_record',return_value=[]):
    v=compute_score(ground_truth='t',extra_info=info)
    self.assertAlmostEqual(v['score'],.9);self.assertEqual(v['oracle_sar'],0.)
if __name__=='__main__':unittest.main()
