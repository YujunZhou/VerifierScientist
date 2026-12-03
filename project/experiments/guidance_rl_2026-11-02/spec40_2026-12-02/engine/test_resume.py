"""CPU regression for exact revision of the retirement/phase replay state machine."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import run
import storage
from common import hashfile, publish, read


def make_shards(cp):
    actor = cp/'actor'
    actor.mkdir(parents=True)
    (cp/'data.pt').write_bytes(b'CPU fixture, sampler')
    for name in ('model','optim','extra_state'):
        for rank in range(3):
            (actor/f'{name}_world_size_3_rank_{rank}.pt').write_text(f'{cp.name} {name} {rank}')


def run_stub(command, env, log):
    attempt = log.parent
    before = read(attempt/'identity.json')['start']
    target = read(attempt/'identity.json')['target']
    cfg = read(attempt/'reward_config.json')
    training = cfg['mode']=='train'
    folder = attempt/('train_rollouts' if training else 'val_rollouts')
    folder.mkdir()
    for step in (range(before+1,target+1) if training else [target]):
        tid = cfg['allowed_task_ids'][0]
        key=step+100
        vals={'score':.25, 'vs40_key_hi':0, 'vs40_key_lo':key}
        vals.update({n:0 for n in run.EVAL_KEYS})
        event={'task_id':tid,'domain':'finance'}
        publish(attempt/'audit'/f'{step}.json',
                dict(trace_key=key,arm='main',status='complete',mode=cfg['mode'],reward=vals,
                     update_event=event,count_source='native_train_overlay' if training else 'native_original'))
        (folder/f'{step}.jsonl').write_text(json.dumps(dict(vals,gts=tid,step=step))+'\n')
        if training:
            make_shards(attempt/f'checkpoints/global_step_{step}')
            with (attempt/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step,data={'actor/grad_norm':.1,'actor/lr':1e-6,'actor/pg_loss':.04}))+'\n')


class RecoveryTest(unittest.TestCase):
    def test_only_development_uses_two_workers_without_padding(self):
        from common import cmd_for, VALID
        self.assertEqual(len(run.file_ids(VALID)),2)
        for mode,size,workers in [('validation',2,2),('test',60,4),('train',192,4)]:
            opts=dict(arg.split('=',1) for arg in cmd_for(mode,7,Path('/tmp/attempt'),None) if '=' in arg)
            self.assertEqual(int(opts['actor_rollout_ref.rollout.agent.num_workers']),workers)
            self.assertEqual(size%workers,0)
            if mode=='validation':self.assertEqual(opts['data.val_batch_size'],'2')

    def test_full_restart_with_deleted_shards_and_partial_final_cleanup(self):
        with TemporaryDirectory() as d, patch.object(run,'run_proc',side_effect=run_stub) as launch:
            spec = Path(d)
            arm = spec/'runs/main'
            table = spec/'table.json'
            publish(table,{'schema':1})
            order = {k:['train'] for k in range(1,29)}
            def phase(name,mode,start,end,prior):
                state=run.make_phase(arm/name,mode,start,end,prior,table,'main',{'TMPDIR':d},order,['train'],['val'],['test'])
                return Path(state['checkpoint']) if state['checkpoint'] else None
            def walk():
                cp=None
                phase('validation_00','validation',0,0,cp)
                for end in (7,14,21,28):
                    cp=phase(f'train_{end:02}','train',end-7,end,cp)
                    storage.after_train(arm,arm/f'train_{end:02}')
                    phase(f'validation_{end:02}','validation',end,end,cp)
                phase('test_28','test',28,28,cp)
                return cp
            with patch.object(storage,'SPEC',spec):
                final=walk()
                self.assertEqual(launch.call_count,10)
                with self.assertRaises(FileNotFoundError):storage.finish(arm)
                first=Path(read(arm/'train_07/complete.json')['checkpoint'])
                self.assertFalse((first/'data.pt').exists())
                self.assertTrue((first/'spec40_manifest.json').is_file())
                self.assertEqual(walk(),final)
                self.assertEqual(launch.call_count,10)
                report=spec/'eval/reports/main.json'
                publish(report,['synthetic'])
                publish(arm/'report.accepted.json',
                        {'report_sha256':hashfile(report),'test_sha256':hashfile(arm/'test_28/complete.json')})
                original=Path.unlink
                fail=final/'actor/optim_world_size_3_rank_1.pt'
                def interrupt(path,*args,**kwargs):
                    if path==fail:raise InterruptedError('injected after first optimizer unlink')
                    return original(path,*args,**kwargs)
                with patch.object(Path,'unlink',interrupt), self.assertRaises(InterruptedError):
                    storage.finish(arm)
                self.assertEqual(read(final/'spec40_retirement.json')['state'],'pending')
                self.assertEqual(walk(),final)
                storage.finish(arm)
                storage.finish(arm)
                self.assertEqual(read(final/'spec40_retirement.json')['state'],'applied')
                self.assertEqual(len(list((final/'actor').glob('model_*.pt'))),3)
                self.assertEqual(len(list((final/'actor').glob('optim_*.pt'))),0)
                self.assertEqual(launch.call_count,10)
                receipt=read(arm/'validation_07/complete.json')
                Path(next(iter(receipt['output_sha256']))).write_text('corrupt')
                with self.assertRaisesRegex(ValueError,'completed phase outputs changed'):
                    walk()


if __name__=='__main__':
    unittest.main()
