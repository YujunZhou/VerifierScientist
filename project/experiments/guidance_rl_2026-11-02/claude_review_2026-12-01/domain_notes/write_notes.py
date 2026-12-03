"""Write notes with the stronger model. Uses ONLY stripped public material (dn_common.strip_* through run_defs.writer_user,
and for N3 dn_common.public_runs). Never calls any eval_ function.
Usage: write_notes.py N1                 -> notes/N1_generic.json  (no domain material at all)
       write_notes.py N2 <domain,...>    -> notes/N2_<domain>_<half>.json, one per half, written from that half's tasks
       write_notes.py N3 <domain,...>    -> notes/N3_<domain>_<half>.json, N2 material + logged actions of that half's tasks"""
import sys, json
from dn_common import *
import run_defs as RD

VERSION = 'v1'
EFFORT, MAX_OUT = 'medium', 12000
N3_RUNS = 6            # logged runs per note: one run from each of up to 6 tasks of the writing half


def n3_logs(domain, tids):
    """One stored run (smallest sha of run id) from each of up to N3_RUNS tasks (smallest sha of task id) of the writing half."""
    tiers = ('design',) if domain in KNOWN else ('check', 'confirm')
    by = collections.defaultdict(list)
    for tier in tiers:
        for r in public_runs(tier):
            if r['domain'] == domain and r['task_id'] in tids:
                by[r['task_id']].append(r)
    picked = [min(by[t], key=lambda r: sha(r['traj_id'])) for t in sorted(by, key=sha)[:N3_RUNS]]
    return picked


def write(cond, domain=None, half=None):
    name = f'{cond}_generic' if domain is None else f'{cond}_{domain}_{half}'
    f = DN / 'notes' / f'{name}.json'
    if f.exists():
        print(name, 'exists'); return
    meta = dict(condition=cond, domain=domain, half=half, writer_model=MODEL_WRITER, reasoning_effort=EFFORT, version=VERSION,
                writer_prompt_sha256=sha(RD.WRITER[cond]))
    if cond == 'N1':
        user = 'No task texts are provided. Write the general note.'
    else:
        tids = halves(domain)[half]
        user = RD.writer_user(domain, tids)
        meta.update(written_from_tasks=tids, n_tasks=len(tids))
        if cond == 'N3':
            recs = n3_logs(domain, set(tids))
            assert all(r['task_id'] in tids for r in recs)
            user += '\n' + RD.logs_text(recs)
            meta.update(logged_runs=[r['traj_id'] for r in recs], logged_run_tasks=[r['task_id'] for r in recs])
    for k in ('tool_necessity', 'access_rules', 'completion_checkpoints', 'ground_truth_tool_paths', 'mock_response'):
        assert k not in user, k                # crude last-line check on the prompt itself; the full audit is audit_prompts.py
    before = own_spent()
    note = paid_call(RD.WRITER[cond], user, RD.Note, model=MODEL_WRITER, tag=f'note:{name}', salt=f'domain_notes_2026-12-02:write:{name}:{VERSION}',
                     stage=f'write:{cond}', effort=EFFORT, max_output_tokens=MAX_OUT).model_dump()
    meta.update(input_chars=len(user), input_sha256=sha(user), usd=round(own_spent() - before, 5),
                words=dict(tool_note=len(note['tool_note'].split()), info_note=len(note['info_note'].split())))
    f.write_text(json.dumps(dict(meta=meta, **note), ensure_ascii=False, indent=1) + '\n')
    (DN / 'notes' / f'{name}.md').write_text(f"# {name}\n\n## tool_note\n\n{note['tool_note']}\n\n## info_note\n\n{note['info_note']}\n\n## switches\n\n{json.dumps(note['switches'])}\n")
    print(name, meta['words'], note['switches'], 'usd', meta['usd'], 'own total', round(own_spent(), 4), flush=True)


if __name__ == '__main__':
    cond = sys.argv[1]
    if cond == 'N1':
        write('N1')
    else:
        for d in sys.argv[2].split(','):
            assert d in KNOWN + OTHER
            for h in ('a', 'b'):
                write(cond, d, h)
