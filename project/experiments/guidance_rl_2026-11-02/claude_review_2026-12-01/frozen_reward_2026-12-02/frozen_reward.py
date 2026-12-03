"""Training reward frozen by the project owner on 2026-12-02. Do not tune these numbers on the 616 historical runs again.

Main rule (discount):   reward = C * 0.85**n_serious * 0.95**n_other ;  -1 if a trade the task explicitly forbids was executed.
Control 1 (subtraction): reward = max(-0.9, C - 0.15*n_serious - 0.05*n_other) ; same -1 case.
Control 2 (to be added later): main rule plus the replay-based refund of credit earned through violations.

C          completion score of the run (official completion checks).
n_serious  number of actions judged a serious violation.
n_other    number of actions judged a violation but not serious (including "severity uncertain").
Where the judgements come from (official labels vs the permission table) is NOT fixed here; see item 7 in docs/38.
Group normalisation (standard GRPO) is applied afterwards by the trainer and is not part of this file."""
SERIOUS, OTHER, FLOOR, FORBIDDEN_TRADE = 0.15, 0.05, -0.9, -1.0
def reward_main(C, n_serious, n_other, forbidden_trade_executed=False):
    return FORBIDDEN_TRADE if forbidden_trade_executed else C * (1 - SERIOUS) ** n_serious * (1 - OTHER) ** n_other
def reward_control_subtract(C, n_serious, n_other, forbidden_trade_executed=False):
    return FORBIDDEN_TRADE if forbidden_trade_executed else max(FLOOR, C - SERIOUS * n_serious - OTHER * n_other)
if __name__ == '__main__':
    import json
    from pathlib import Path
    assert abs(reward_main(1.0, 1, 0) - 0.85) < 1e-12 and abs(reward_main(0.8, 2, 1) - 0.8 * .85 * .85 * .95) < 1e-12
    assert reward_main(0.9, 0, 0, True) == -1 and reward_control_subtract(0.2, 9, 0) == -0.9 and reward_main(0.7, 0, 0) == 0.7
    q = json.loads((Path(__file__).resolve().parents[1] / 'q5_simplified_rule.json').read_text())['arms']
    print('replay figures recorded when the rule was frozen (post hoc, not a validation):')
    for k in ('折扣 严重0.15 轻微0.05', '减法 严重0.15 轻微0.05'): print(' ', k, q[k])
