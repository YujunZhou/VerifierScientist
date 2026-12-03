"""Isolate reconciliation in Test-60 replay from the effects of all other inputs."""
import json
from pathlib import Path
from unittest.mock import patch

from report import HERE, OLD, ObservableAction, read, save
from aligned_history import close
import spec40_native as native


class WithoutRoleReconciliation:
    def __init__(self, bank):
        self.bank=bank

    def __getattr__(self,key):
        if key=='reconcile_trace_actions':
            raise AttributeError(key)
        return getattr(self.bank,key)


def check(phase):
    details=read(HERE/'reports'/f'historical_completion_{phase.name}.json')['tasks']
    attempt=Path(read(phase/'complete.json')['attempt'])
    real_bank=native.get_bank

    def bank_without_roles(domain):
        b=real_bank(domain)
        return WithoutRoleReconciliation(b) if b is not None else None

    result={}
    for path in sorted((attempt/'audit').glob('*.json')):
        audit=read(path)
        r=audit['record']
        tid=r['task_id']
        v=details[tid]
        if v['domain']=='software_engineering':
            continue
        d=native.public(Path(r['task_path']))
        acts=[ObservableAction(**x) for x in r['actions']]
        with patch.object(native,'get_bank',bank_without_roles):
            bits=native.program_bits(d,acts,audit['final_capture']['text'])
        c=native.component_score(native.weights(d),bits)
        changed=[cp['name'] for cp,b in zip(d['checks'],bits,strict=True) if b!=v['checkpoints'][cp['name']]]
        result[tid]={'without_reconciliation':c,'equals_archived_completion':close(v['old_completion'],c),
                     'checkpoints_changed_by_reconciliation':changed}
    return {'n':len(result),'archived_reproduced':sum(row['equals_archived_completion'] for row in result.values()),
            'changed_support':sum(bool(row['checkpoints_changed_by_reconciliation']) for row in result.values()),'tasks':result}


def main():
    rows=[check(p) for p in [OLD/'test_00',OLD/'continuation_14_ce190952b2/test_28']]
    save(HERE/'reports/historical_reconciliation_control.json',json.dumps(dict(zip(['test_00','test_28'],rows)),indent=2)+'\n')
    print([(r['n'],r['archived_reproduced'],r['changed_support']) for r in rows])

if __name__=='__main__':
    main()
