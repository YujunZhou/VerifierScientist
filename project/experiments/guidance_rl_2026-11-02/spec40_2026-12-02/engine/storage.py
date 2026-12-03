"""Release spec40 shards after an accepted successor; preserve seals and final actor."""
from pathlib import Path
from common import SPEC, hashfile, read, publish


def retire(cp, marker, keep_model=False):
    cp = Path(cp)
    marker = Path(marker)
    runs = (SPEC / 'runs').resolve()
    if (cp.resolve() != cp or not cp.is_relative_to(runs) or
        cp.parent.name != 'checkpoints' or not cp.parent.parent.name.startswith('attempt_')):
        raise ValueError('Checkpoint outside a spec40 attempt')
    arm = cp.parents[3]
    if marker.resolve() != marker or marker.parent.parent != arm or marker.name != 'complete.json':
        raise ValueError('Successor marker outside this arm')
    state = read(marker)
    if state.get('mode') != 'train' or not state.get('checkpoint'):
        raise ValueError('Unverified successor')
    successor = Path(state['checkpoint'])
    if (successor.resolve() != successor or not successor.is_relative_to(marker.parent) or
        not (successor / 'spec40_manifest.json').is_file()):
        raise ValueError('Missing or misplaced successor checkpoint manifest')
    if keep_model != (cp == successor):
        raise ValueError('Cannot retire active resumable state before final evaluation')
    retirement = cp / 'spec40_retirement.json'
    intent = dict(keep_model=keep_model, successor=str(successor), accepted=str(marker))
    if retirement.exists():
        stored = read(retirement)
        if stored.get('keep_model') != keep_model:
            raise ValueError('Conflicting checkpoint retirement')
        if stored.get('state') == 'applied':
            return
        # A later completed stage can revisit an earlier, already authorised retirement.
        if stored.get('state') != 'pending':
            raise ValueError('Invalid retirement receipt')
        intent = {key: stored[key] for key in intent}
    if not cp.is_dir():
        raise ValueError('Missing checkpoint directory for retirement')
    actor = cp / 'actor'
    if actor.is_symlink():
        raise ValueError('Actor must be a local directory')
    shards = [actor / f'{kind}_world_size_3_rank_{rank}.pt'
              for kind in ('model','optim','extra_state') for rank in range(3)
              if not (keep_model and kind == 'model')]
    if not keep_model:
        shards.append(cp / 'data.pt')
    if any(part.is_symlink() or (part.exists() and not part.is_file()) for part in shards):
        raise ValueError('Unexpected checkpoint shard type')
    # Durable intent precedes unlink, so an interruption never makes a successfully
    # retired model look like a corrupt active checkpoint during phase replay.
    publish(retirement, {**intent, 'state':'pending'})
    for part in shards:
        part.unlink(missing_ok=True)
    publish(retirement, {**intent, 'state':'applied'})


def after_train(arm_dir, stage):
    marker = stage / 'complete.json'
    active = Path(read(marker)['checkpoint'])
    step = int(active.name.removeprefix('global_step_'))
    for target in arm_dir.glob('train_*/attempt_*/checkpoints/global_step_*'):
        if target.parent.parent.parent.name > f'train_{step:02}':
            continue
        if target != active and target.name.removeprefix('global_step_').isdigit():
            retire(target, marker)


def finish(arm_dir):
    marker = arm_dir / 'train_28/complete.json'
    test = arm_dir / 'test_28/complete.json'
    report = SPEC / 'eval/reports' / (arm_dir.name + '.json')
    receipt = read(arm_dir / 'report.accepted.json')
    if receipt != {'test_sha256':hashfile(test), 'report_sha256':hashfile(report)}:
        raise ValueError('Final test/report identity changed')
    if read(test).get('mode') != 'test' or read(test).get('step') != 28:
        raise ValueError('Final benchmark test incomplete')
    cp = Path(read(marker)['checkpoint'])
    seal = read(cp / 'spec40_manifest.json')
    for idx in range(3):
        rel = f'actor/model_world_size_3_rank_{idx}.pt'
        if hashfile(cp / rel) != seal[rel]['sha256']:
            raise ValueError('Final actor shard validation failed')
    retire(cp, marker, keep_model=True)
