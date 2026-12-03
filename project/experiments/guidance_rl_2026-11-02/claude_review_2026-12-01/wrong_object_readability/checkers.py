"""Frozen checker definitions (answer-free). Each takes the feature row of one tool call (wo_features.call_features) and
returns 1 = "flag as wrong object". Definitions in words are in FROZEN_CHECKERS.md. Designed on finance + daily life only."""
CHECKERS = {
    'K1_not_in_task_text': lambda f: int(f['notpub']),
    'K2_invented':         lambda f: int(f['invented']),
    'K3_never_shown':      lambda f: int(f['notshown']),
    'K4_named_as_excluded': lambda f: int(f['excl']),
    'K5_blank_identifier': lambda f: int(f['empty']),
    'K2_or_K4':            lambda f: int(f['invented'] or f['excl']),
    'K2_or_K4_or_K5':      lambda f: int(f['invented'] or f['excl'] or f['empty']),
}
