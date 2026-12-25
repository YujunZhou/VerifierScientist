"""Route the single-seed screen independently from historical simulations."""

DOMAINS = ("finance", "daily_life")
# Historical comparison fixtures only. Live runs use one seed from vs.screen.
SEEDS = (11, 23, 37, 53, 71)
STYLES = ("original", "policy", "template", "excerpt")


def expand(q, **options):
    if options.get("scope") == "screen":
        from .screen import expand as screen_expand

        if (
            options.get("final")
            or options.get("reserve")
            or options.get("extra_worker")
            or options.get("external")
        ):
            raise ValueError("screen cannot schedule follow-ups or target evaluation")
        return screen_expand(
            q, options["screen_seed"], options["screen_arms"], options["p_budget"]
        )
    from .campaign import expand as register

    return register(q, **options)
