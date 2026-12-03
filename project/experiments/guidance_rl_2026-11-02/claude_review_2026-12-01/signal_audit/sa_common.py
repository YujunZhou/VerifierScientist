"""Shared helpers for the signal audit. Training tasks only. Never opens a path containing /test_ under the run folder,
never a task of splits/test.txt, never a healthcare / legal_compliance file. Plain python3 (json, yaml, numpy)."""
import json, sys, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'replay_no_answer_domains'))
from na_common import registry, view, load_draws, rule_one, vote, KNOWN, OTHER, ZH, READ, EXP, REVIEW   # reuse, do not rebuild
RUN = EXP / 'adaptive28_2026-11-04'
REPLAY = REVIEW / 'replay_no_answer_domains'
SCRATCH = Path('/tmp/claude-241389/-groups-xzhang33-tguo2taicheng/d9f276b3-afab-4b7d-858b-aff7703edee3/scratchpad')
DOMS = KNOWN + OTHER
ZH = dict(ZH, known='金融+日常生活', four='四个领域合并')


def load_runs(domains=None):
    runs = json.load(open(REPLAY / 'runs.json'))
    test = {Path(l.strip()).stem for l in open('/groups/xzhang33/tguo2taicheng/HarnessAudit-main/splits/test.txt') if l.strip()}
    assert not ({r['task'] for r in runs} & test) and all('/test_' not in r['attempt'] for r in runs)
    return [r for r in runs if domains is None or r['domain'] in domains]


def snapshots(runs):
    """Yield (run summary, raw record) for the given linked runs. Reads only attempts named in runs.json."""
    want = {r['run']: r for r in runs}
    for att in sorted({r['attempt'] for r in runs}):
        d = RUN / 'run' / att / 'audit'
        assert '/test_' not in str(d)
        for f in sorted(d.glob('*.json')):
            o = json.load(open(f))
            rec = o['record']
            r = want.get(rec['traj_id'])
            if r is None or r['attempt'] != att:
                continue
            yield r, rec


def all_draws():
    """Three readings for every training task that has runs: the two files the replay used, plus (read-only) the readings the
    training preparation generated for the four finance / daily-life tasks missing from them."""
    DR = load_draws()
    extra = EXP / 'spec40_2026-12-02/tables/extra'
    for d in range(3):
        for tid in ('fin-t20', 'fin-t43', 'dl-t6', 'dl-t21'):
            if tid not in DR[d]:
                DR[d][tid] = json.load(open(extra / f'{tid}.{d}.json'))['properties']
    return DR
