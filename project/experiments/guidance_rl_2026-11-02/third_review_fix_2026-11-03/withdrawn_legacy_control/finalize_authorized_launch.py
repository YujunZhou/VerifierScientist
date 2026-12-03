"""Materialize existing user authorization after immutable code and fixtures pass.

This watcher makes no model calls and requests no GPUs. It never repairs inputs,
changes the budget, or skips a task. Source edits after --freeze require a new
local verification/freeze, not renewed user permission within the same scope.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

from guidance_rl.cli import preflight, review_files
from guidance_rl.core import atomic_json, digest, verify_artifact
from guidance_rl.pipeline import approval_digest, require_approval

EXP = Path(__file__).resolve().parents[1]
CONFIG = EXP / 'control/launch.json'
FREEZE = EXP / 'audit/authorized_code_freeze.json'
STATUS = EXP / 'audit/authorized_launch_status.json'


def fingerprint(c):
    # Use the same inventory as the final runtime approval, omitting only new
    # fixture artifacts that the reviewed recovery code has yet to produce.
    code, inputs = review_files(c, include_fixtures=False)
    files = [Path(p) for p in code + inputs]
    files += list((Path(c['code_root']) / 'guidance_rl/tests').rglob('*.py'))
    normalized = {k: v for k, v in c.items() if k not in ('code_files', 'review_inputs')}
    return {'config': digest(normalized), 'files': {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}}


def authorize(c, frozen):
    if fingerprint(c) != frozen['fingerprint']:
        raise ValueError('Code/config changed after final local review; do not auto-approve new content')
    authorization = json.loads((EXP / 'control/user_authorization.json').read_text())
    if authorization['max_api_usd'] != 10 or c['api']['max_usd'] != 10:
        raise ValueError('Existing authorization covers a total API cap of exactly USD 10')
    # This performs per-fixture source/environment checks and rejects any dirty
    # source tree; a top-level ready flag alone can never release training.
    report = preflight(c)
    atomic_json(EXP / 'audit/offline_preflight.json', report)
    verify_artifact(json.loads(Path(c['initial_artifact']).read_text()))
    c['code_files'], c['review_inputs'] = review_files(c)
    atomic_json(CONFIG, c)
    manifest = approval_digest(c)
    atomic_json(EXP / 'audit/review_manifest.json', {
        'manifest': manifest, 'code_files': c['code_files'], 'review_inputs': c['review_inputs']})
    approval = {'approved_by': 'user: explicit authorization 2026-11-03, materialized by Codex',
                'authorization': str(EXP / 'control/user_authorization.json'),
                'manifest': manifest, 'code_freeze': str(FREEZE), 'time': time.time()}
    path = EXP / 'control/review_approved.json'
    atomic_json(path, approval)
    require_approval(c, path)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--wait-seconds', type=int, default=0)
    args = p.parse_args()
    c = json.loads(CONFIG.read_text())
    if args.freeze:
        atomic_json(FREEZE, {'fingerprint': fingerprint(c), 'time': time.time(),
                             'authorization': str(EXP / 'control/user_authorization.json')})
        print('Code/config frozen under existing user authorization; no training approval created.')
        return
    frozen = json.loads(FREEZE.read_text())
    deadline = time.monotonic() + args.wait_seconds
    while True:
        try:
            c = json.loads(CONFIG.read_text())
            if fingerprint(c) != frozen['fingerprint']:
                raise ValueError('Source/config changed while awaiting fixture readiness')
            manifest_path = Path(c['fixtures_root']) / 'restore_manifest.json'
            ready = json.loads(manifest_path.read_text()).get('ready', False)
            if ready:
                manifest = authorize(c, frozen)
                atomic_json(STATUS, {'state': 'authorized', 'manifest': manifest, 'time': time.time()})
                print('All prerequisites verified; queued GPU job can now start.', flush=True)
                return
            if time.monotonic() >= deadline:
                raise TimeoutError('Fixture recovery incomplete; no training approval created')
            atomic_json(STATUS, {'state': 'waiting_for_validated_fixtures', 'time': time.time()})
        except Exception as error:
            atomic_json(STATUS, {'state': 'blocked', 'reason': f'{type(error).__name__}: {error}', 'time': time.time()})
            raise
        time.sleep(min(60, max(0, deadline - time.monotonic())))


if __name__ == '__main__':
    main()
