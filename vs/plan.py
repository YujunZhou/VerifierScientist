"""Public schedule for every new campaign. Never loads a historical DAG."""

DOMAINS = ("finance", "daily_life")
SEEDS = (11, 23, 37, 53, 71)
STYLES = ("original", "policy", "template", "excerpt")


def expand(q, **options):
    from .campaign import expand as register

    return register(q, **options)
