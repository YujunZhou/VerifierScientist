"""G02 全部用假回复、假会话和临时目录，保留真实 Team、脚本入口及并发文件操作。"""
import contextlib
import io
import os
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
import json
import zipfile
from unittest.mock import patch

import fleet
import queue_g02 as q
import prefix_probe as pp
import sources_g02 as src
import test_episodes as t
import test_selector as st
from validation import validate_selector,validate_block

def init(root):
    for k in ('claims','blocks','decisions','attempts','receipts','retired'):
        (root/k).mkdir()
    (root/'run.lock').touch()

def answer(k,d):
    if k=='worker':return t.REPORT
    if k=='retry':return t.DELEGATE
    if k=='A':return t.FINAL if d['history'] else t.WRITE
    if k=='B':return t.FINAL if d['history'] else t.DELEGATE
    return t.BODY+' '+k

class Fake:
    def __init__(self,s):
        self.s=s
        self.sel=st.Engine()

    def generate(self,messages,**kw):
        if messages[0]['content'].startswith('Review only public evidence'):
            return self.sel.generate(messages,**kw)
        return self.s.generate(messages,**kw)

def synthetic(v,split='P',case='ordinary',factory=answer):
    s=t.Synthetic(v.rollout,factory,split=split,case=case)
    s.row.family='F01'
    return NS(rollout=v.rollout,harness=s.h),s.row,Fake(s)

class Fleet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v=pp.modules(t.REPO)
    def test_release_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            marker=root/'REVISION'
            for invalid in (None, src.BASE_HEAD, 'main', 'a'*39, 'a'*41):
                if invalid is not None:
                    marker.write_text(invalid)
                with self.assertRaises(ValueError):
                    src.revision(root)
            marker.write_text('1'*40)
            self.assertEqual(src.revision(root), '1'*40)
            with self.assertRaisesRegex(ValueError, "this release"):
                src.load_repo(root)

    def test_changed_release_cannot_resume(self):
        repo=t.REPO.resolve()
        plan=dict(format=fleet.FORMAT,pack=fleet.check_pack(),base_head=src.BASE_HEAD,
                  head='1'*40,repo=str(repo))
        with patch.object(q,'read',return_value=plan), patch.object(src,'revision',return_value='2'*40):
            with self.assertRaisesRegex(ValueError,'batch version'):
                fleet.read_plan(repo)

    def test_selection(self):
        for edits in (None,{4:'bad'}, {0:'bad', 2:'bad'},{5:dict(scores=[])}):
            validate_selector(st.run(st.Engine(edits)))
    def test_pair(self):
        for part,case,ans in [('P','ordinary',answer),('T','ordinary',answer),
                              ('P','counter',answer),('P','c7',answer),('T','ordinary',lambda k,d:t.FINAL)]:
            v,row,f=synthetic(self.v,part,case,ans)
            b=fleet.pair(v,fleet.Meter(f),row,0,'00-0123456789ab',{'batch':'local'})
            self.assertNotIn(t.SECRET,json.dumps(b))
            self.assertNotIn(t.BODY,json.dumps(b))
            self.assertNotIn(t.RECEIPT,json.dumps(b))
            self.assertEqual(b['selector']['status'],'ok' if ans is answer else 'skipped')
            b['roots'][0]['B']['B']=3
            with self.assertRaises(ValueError):validate_block(b,row,0,'local')
    def test_source_boundaries(self):
        rows=src.plan(self.v)
        self.assertEqual(len(rows),40)
        self.assertEqual(len({r.family for r in rows.values()}),20)
        self.assertEqual(fleet.structure(rows)['base_blocks'],96)
        allow=src.needed(self.v,rows,runtime=True)
        self.assertEqual(len([p for p in allow if '/private/' in p]),40)
        self.assertEqual(len([p for p in allow if '/security/' in p]),8)
        for d in src.DOMAINS:
            m=self.v.harness._manifest(d,target=False)
            for split in ('Q','V'):
                for k in m[split]: self.assertFalse(any(k in s for s in allow))
            for k in m['T']:self.assertFalse(any('/security/'+k in s for s in allow))
    def test_all_arms_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            init(root)
            v,row,engine=synthetic(self.v)
            rows={row.alias:row}
            plan=dict(batch='local',head='a'*40,pack='stub',model_sha256='0'*64,structure=fleet.structure(rows))
            owner='00-100000000000'
            r=dict(owner=owner,node=0,batch='local',verified=True,completed=[],usage=pp.usage(),success=True,
                stage='closed',warmup_usage=pp.usage(),gpu_hours=0,tokenizer='a'*64,
                warmup_checks=[dict(temperature=t,requests=8,seed=11,matched=True) for t in (0.,.7)])
            q.write_once(root/'attempts'/(owner+'.json'),{})
            fleet.work(root,plan,v,rows,owner,engine,r)
            q.write_once(root/'receipts'/(owner+'.json'),r)
            self.assertEqual(len(r['completed']),8)
            with contextlib.redirect_stdout(io.StringIO()):
                fleet.aggregate(root,plan,rows)
            with zipfile.ZipFile(root/'return.zip') as f:
                self.assertEqual(sorted(f.namelist()),['analysis.json','summary.json'])
                meta=json.loads(f.read('summary.json'))
                self.assertEqual(meta['roots'],16)
                self.assertEqual(meta['head'],plan['head'])
                self.assertEqual(meta['base_head'],src.BASE_HEAD)
                self.assertNotIn(t.SECRET.encode(),f.read('analysis.json'))
    def test_contention(self):
        rows=src.plan(self.v)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            init(root)
            (root/'PAUSE').touch()
            self.assertIsNone(q.claim(root,rows,12,'paused'))
            (root/'PAUSE').unlink()
            def node(i):
                out=[]
                while True:
                    job=q.claim(root,rows,i,str(i))
                    if not job: return out
                    out.append(job)
            with ThreadPoolExecutor(max_workers=12) as pool:
                taken=sum(pool.map(node,range(12)),[])
            self.assertEqual(sorted(taken),sorted(q.jobs(rows,0)))
            self.assertFalse(list((root/'blocks').iterdir()))
            job=taken[0]
            q.write_once(q.output(root,job),dict(owner='missing'))
            with self.assertRaises(FileExistsError):q.write_once(q.output(root,job),dict())
            with fleet.locked(root/'run.lock',False):
                with self.assertRaises(ValueError):
                    with fleet.locked(root/'run.lock',True):pass
            with contextlib.redirect_stdout(io.StringIO()):
                fleet.retire(root,{},rows)
            self.assertEqual(len(list((root/'claims').iterdir())),0)
            self.assertEqual(len(list(q.available(root,rows,0))),96)
