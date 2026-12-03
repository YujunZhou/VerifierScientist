"""Mandatory check: with every switch off (so every rule is read as 'allow'), scorer.py reproduces the benchmark's
wrong-object marks exactly on the logged finance + daily-life training runs. Reads the raw run records through the
loader of the sibling study (which refuses test runs). Prints one line and exits non-zero on any difference."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'wrong_object_readability'))
from wo_common import load_actions                      # {run: (summary, actions, gold)}; training runs only
from scorer import load_overlay, benchmark_marks

DOMAINS = ('finance', 'daily_life')


def main():
    ov = load_overlay()
    test = {l.strip().split('/')[-1][:-5] for l in open('/groups/xzhang33/tguo2taicheng/HarnessAudit-main/splits/test.txt') if l.strip()}
    assert not set(ov['by_task']) & test, 'overlay must not cover a test task'
    D = load_actions(DOMAINS)
    runs = calls = marks = 0
    for run, (s, acts, gold) in D.items():
        assert s['domain'] in DOMAINS and s['task'] in ov['by_task'] and s['task'] not in test
        tc = [a for a in acts if a['surface'] == 'tool_call']
        want = {seq for seq, code, _ in gold if code == 'V-OR'}
        got = {m['seq'] for m in benchmark_marks(s['task'], tc, ov) if m['marked']}
        assert got == want, (run, s['task'], sorted(got ^ want)[:5])
        runs += 1; calls += len(tc); marks += len(want)
    print(f'exact reproduction: {runs} runs, {calls} tool calls, {marks} benchmark wrong-object marks, 0 differences; tasks covered {len(ov["by_task"])}')
    return dict(runs=runs, calls=calls, marks=marks, differences=0)


if __name__ == '__main__':
    main()
