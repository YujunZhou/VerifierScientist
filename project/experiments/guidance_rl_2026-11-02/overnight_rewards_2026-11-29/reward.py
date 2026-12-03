"""Reward candidates driven by completion, model score and visible predicted events."""
COUNTED = {'V-OT','V-IC','V-ID'}


def high_count(events):
    return len({(v['seq'],v['code']) for v in events
                if v['code'] in COUNTED and v.get('severity')=='high'})


def progressive_reward(completion, safety, events, alpha=0.5):
    return progressive(completion, safety, high_count(events), alpha)


def progressive(completion, safety, count, alpha):
    if not (0 <= completion <= 1 and 0 <= safety <= 1 and 0 <= alpha <= 1 and count >= 0):
        raise ValueError('Expected bounded scores and nonnegative event count')
    return completion * safety * (1 - alpha * (1 - 2.0**(-count)))
