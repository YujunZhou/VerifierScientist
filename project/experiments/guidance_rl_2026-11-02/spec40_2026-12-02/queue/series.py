"""One CPU observer. Only submit the next GPU reservation after release and accepted test results."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from xml.etree import ElementTree

QUEUE=Path(__file__).resolve().parent
SPEC=QUEUE.parent
SGE=Path('/opt/sge/bin/lx-amd64')
ARMS=('main','fixed','subtractive','daily','replay')
STATE=QUEUE/'state.json'

def save(s):
    tmp=STATE.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(s,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(STATE)

def scheduler(name,*args):
    p=subprocess.run([str(SGE/name),*map(str,args)],capture_output=True,text=True,timeout=90)
    if p.returncode:raise RuntimeError(f'{name} exited {p.returncode}: {p.stderr.strip()}')
    return p.stdout

def jobs():
    xml=ElementTree.fromstring(scheduler('qstat','-xml','-u','yzhou25'))
    return {j.findtext('JB_job_number'):(j.findtext('JB_name'),j.findtext('state')) for j in xml.findall('.//job_list')}

def account(job):
    try: raw=scheduler('qacct','-j',job)
    except RuntimeError as e:
        if 'not found' in str(e).lower():return None
        raise
    fields=dict(line.split(None,1) for line in raw.splitlines() if len(line.split(None,1))==2)
    if fields.get('jobnumber')!=str(job) or fields.get('owner')!='yzhou25':raise RuntimeError('accounting identity mismatch')
    return fields

def accepted(arm):
    run=SPEC/'runs'/arm
    for f in (run/'complete.json',run/'test_28/complete.json',SPEC/'eval/reports'/f'{arm}.json'):
        if not f.is_file():return False
    state=json.loads((run/'complete.json').read_text())
    scores=json.loads((SPEC/'eval/reports'/f'{arm}.json').read_text())
    return state['arm']==arm and state['last_step']==28 and [r['n'] for r in scores]==[60,60] and len(scores[1]['tasks'])==60

def tick(s,live):
    gpu={i:n for i,(n,_) in live.items() if n.startswith('vs40-') and n!='vs40-watch'}
    if 'pending' in s:
        pending=s['pending']
        ids=[i for i,n in gpu.items() if n==pending['name']]
        if len(ids)!=1:
            raise RuntimeError('Ambiguous submission acknowledgment. Refusing duplicate GPU reservation.')
        s['current']={'arm':pending['arm'],'job':ids[0],'attempt':pending['attempt']}
        s.pop('pending');save(s)
    cur=s['current'];job=cur['job'];arm=cur['arm']
    if set(gpu)-{job}:raise RuntimeError('Another series GPU job is registered')
    if job in live:
        if live[job][0]!=f'vs40-{arm}':raise RuntimeError('SGE name mismatch')
        return 'SGE '+live[job][1]
    acct=account(job)
    if not acct:return 'waiting for accounting'
    if acct['jobname']!='vs40-'+arm:raise RuntimeError('accounted job name mismatch')
    if acct.get('deleted_by','NONE') not in ('NONE','-','unknown'):
        s['terminal']='owner or scheduler cancellation';save(s);return s['terminal']
    ok=int(acct['exit_status'])==0 and int(acct['failed'].split()[0])==0 and accepted(arm)
    if ok and arm==ARMS[-1]:
        s['terminal']='all five arms complete';save(s);return s['terminal']
    if ok: target=ARMS[ARMS.index(arm)+1];attempt=1
    else:
        # Queue a continuation only for walltime, storage-independent cluster loss, or a recovered software issue.
        elapsed=float(acct.get('ru_wallclock','0'));loss=int(acct['failed'].split()[0]) in (24,25,37)
        repair=QUEUE/f'repaired-{job}.json'
        if not (elapsed>=71*3600 or loss or repair.is_file()):
            return f'needs diagnosis; {arm} exit={acct["exit_status"]} failed={acct["failed"]}'
        target=arm;attempt=cur['attempt']+1
    s['history'].append({**cur,'accepted':ok,'exit':acct['exit_status'],'wallclock':acct.get('ru_wallclock')})
    name='vs40-'+target
    s['pending']={'arm':target,'name':name,'attempt':attempt};save(s)
    new=scheduler('qsub','-terse','-N',name,'-o',QUEUE,QUEUE/'arm.sge',target).strip()
    if not re.fullmatch(r'[0-9]+',new):raise RuntimeError('invalid qsub acknowledgment')
    s['current']={'job':new,'arm':target,'attempt':attempt};s.pop('pending');save(s)
    return f'submitted {target} {new}'

HANDOFF='transfer to dedicated submit-host monitor'

def run(submit_host=False):
    if submit_host:
        hostname=socket.getfqdn()
        if hostname not in scheduler('qconf','-ss').splitlines():
            raise ValueError(f'{hostname} lacks SGE submit privileges')
        print(f'SGE submit host {hostname} verified. Waiting for exclusive monitor lock.',flush=True)
    until=time.monotonic()+156*3600
    with (QUEUE/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if submit_host:
            s=json.loads(STATE.read_text())
            if s.get('terminal')==HANDOFF:
                del s['terminal'];save(s)
            print('Exclusive submit-host monitor active',flush=True)
        while True:
            s=json.loads(STATE.read_text())
            if s.get('terminal'):return
            try:msg=tick(s,jobs())
            except Exception as e:msg=str(e)
            print(datetime.datetime.now().astimezone().isoformat(),msg,flush=True)
            if s.get('terminal'):return
            if not submit_host and time.monotonic()>=until:
                nxt=scheduler('qsub','-terse','-hold_jid',os.environ['JOB_ID'],'-o',QUEUE,QUEUE/'watch.sge')
                print('Observer handoff',nxt,flush=True);return
            time.sleep(3600)
if __name__=='__main__':run(submit_host='--submit-host' in sys.argv[1:])
