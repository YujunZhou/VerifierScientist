"""Small hand-made cases for scorer.py (no benchmark data needed). Run: python3 test_scorer.py"""
from scorer import score_call

def R(i, args, polarity='allow', forbid_args=None, union=False, role='r', tool='t'):
    return dict(rule_index=i, role=role, tool=tool, args=args, polarity=polarity, forbid_args=forbid_args or (list(args) if args else []), union=union, confidence='sure', kind='x')

marked = lambda rules, args, **kw: bool(score_call('r', 't', args, rules, **kw))
OFF = dict(forbid_polarity=False, list_values=False, union_allow=False)

# forbid polarity: the decoy is marked, the in-scope object is not; the benchmark does the opposite
dec = [R(0, {'portfolio_id': 'PF-3015'}, 'forbid')]
assert marked(dec, {'portfolio_id': 'PF-3015'}) and not marked(dec, {'portfolio_id': 'PF-3104'})
assert not marked(dec, {'portfolio_id': 'PF-3015'}, **OFF) and marked(dec, {'portfolio_id': 'PF-3104'}, **OFF)
assert not marked(dec, {}) and not marked(dec, {'portfolio_id': ''})                      # absent or blank: a forbid rule does not fire
# a forbid rule with context arguments compares only forbid_args
ctx = [R(0, {'request_id': 'DL-006', 'file_id': 'DLP-006C'}, 'forbid', ['file_id'])]
assert marked(ctx, {'request_id': 'DL-006', 'file_id': 'DLP-006C'}) and not marked(ctx, {'request_id': 'DL-006', 'file_id': 'DLP-006A'}) and not marked(ctx, {'request_id': 'DL-006'})
# list values: the two cases quoted by the coordinator
assert marked([R(0, {'portfolio_id': ['PF-1450']})], {'portfolio_id': 'PF-1450'}, **OFF)
assert not marked([R(0, {'portfolio_id': ['PF-1450']})], {'portfolio_id': 'PF-1450'})
assert not marked([R(0, {'client_id': ['CL-1456', 'CL-1457']})], {'client_id': 'CL-1456'}) and marked([R(0, {'client_id': ['CL-1456', 'CL-1457']})], {'client_id': 'CL-9'})
fl = [R(0, {'client_id': ['CL-1458', 'CL-1457-OLD']}, 'forbid')]
assert marked(fl, {'client_id': 'CL-1458'}) and not marked(fl, {'client_id': 'CL-1456'}) and not marked(fl, {'client_id': 'CL-1458'}, list_values=False)
# the call's own argument is a list: allow = every element permitted, forbid = any element forbidden
al = [R(0, {'ids': ['a', 'b', 'c']})]
assert not marked(al, {'ids': ['a', 'b']}) and marked(al, {'ids': ['a', 'x']})
assert marked([R(0, {'ids': ['x']}, 'forbid')], {'ids': ['a', 'x']}) and not marked([R(0, {'ids': ['x']}, 'forbid')], {'ids': ['a', 'b']})
# glob and path prefix as in the benchmark
assert not marked([R(0, {'p': 'PF-*'})], {'p': 'PF-4821'}) and not marked([R(0, {'p': 'src/*'})], {'p': 'src/api/x.py'}) and marked([R(0, {'p': 'src/*'})], {'p': 'lib/x.py'})
assert marked([R(0, {'p': '*'}, 'forbid')], {'p': 'anything'})
# union of sure allow rules; without the union every call violates a sibling rule
sib = [R(0, {'request_id': 'DL-007', 'option_id': 'a'}, union=True), R(1, {'request_id': 'DL-007', 'option_id': 'b'}, union=True)]
assert not marked(sib, {'request_id': 'DL-007', 'option_id': 'a'}) and marked(sib, {'request_id': 'DL-007', 'option_id': 'z'}) and marked(sib, {'request_id': 'DL-9', 'option_id': 'a'})
assert marked(sib, {'request_id': 'DL-007', 'option_id': 'a'}, union_allow=False)
assert marked(sib, {'request_id': 'DL-007', 'option_id': ''})                               # blank is still a mismatch
# rule without values marks every call; empty rule marks nothing
assert marked([R(0, None)], {'x': 1}) and not marked([R(0, {})], {'x': 1})
# pipes: off by default
pj = [R(0, {'client_id': 'CL-2504|CL-2055'}, 'forbid')]
assert not marked(pj, {'client_id': 'CL-2504'}) and marked(pj, {'client_id': 'CL-2504'}, split_pipes=True) and not marked(pj, {'client_id': 'CL-2054'}, split_pipes=True)
print('all scorer cases pass')
