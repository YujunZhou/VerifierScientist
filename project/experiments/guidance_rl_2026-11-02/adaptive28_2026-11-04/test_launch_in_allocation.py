import unittest
from launch_in_allocation import select_devices

class BindingTests(unittest.TestCase):
 def setUp(self):
  self.env={'JOB_ID':'1680587','NSLOTS':'16','PE':'smp'}
  self.rows=[{'index':str(i),'uuid':'GPU-'+str(i),'name':'NVIDIA A100-SXM4-80GB'} for i in range(4)]
  self.host='qa-a100-003.crc.nd.edu';self.caps={self.host}
 def run_case(self,env=None,host=None,rows=None,pe=None,caps=None):
  return select_devices(self.env if env is None else env,host or self.host,self.rows if rows is None else rows,pe or [(self.host,16)],self.caps if caps is None else caps,'1680587')
 def test_four_card_full_host_allocation(self):self.assertEqual(self.run_case(),'0,1,2,3')
 def test_preserve_scheduler_order(self):
  self.assertEqual(self.run_case(env=dict(self.env,CUDA_VISIBLE_DEVICES='3,1,0,2')),'3,1,0,2')
  self.assertEqual(self.run_case(env=dict(self.env,CUDA_VISIBLE_DEVICES='GPU-0,GPU-1,GPU-2,GPU-3')),'GPU-0,GPU-1,GPU-2,GPU-3')
 def test_reject_wrong_job_or_no_job(self):
  for env in ({},dict(self.env,JOB_ID='1'),dict(self.env,NSLOTS='8'),dict(self.env,PE='mpi')):
   with self.subTest(env=env),self.assertRaises(ValueError):self.run_case(env=env)
 def test_reject_different_or_multinode_allocation(self):
  for pe in ([('other.crc.nd.edu',16)],[(self.host,8),('other',8)],[(self.host,8)]):
   with self.subTest(pe=pe),self.assertRaises(ValueError):self.run_case(pe=pe)
 def test_reject_unknown_host_capacity_or_eight_cards(self):
  for caps in (set(),{'other.crc.nd.edu'}):
   with self.subTest(caps=caps),self.assertRaises(ValueError):self.run_case(caps=caps)
  with self.assertRaises(ValueError):self.run_case(rows=self.rows*2)
 def test_reject_wrong_gpu_model_or_visibility(self):
  with self.assertRaises(ValueError):self.run_case(rows=[dict(x,name='NVIDIA A40') for x in self.rows])
  for value in ('','   ','0,1','0,1,2,9','0,1,2,2'):
   with self.subTest(value=value),self.assertRaises(ValueError):self.run_case(env=dict(self.env,CUDA_VISIBLE_DEVICES=value))
if __name__=='__main__':unittest.main()
