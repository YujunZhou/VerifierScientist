"""Business aggregate selection, adapted from Online Retail. No outside data at inference."""

from vs.rollout import dump, nonce, read_object

AGGREGATES = (
    (3035, 64325, 1752, 822023, 144307300, 594, 2523, 3167),
    (3069, 67511, 1778, 971478, 159566865, 582, 2503, 3211),
    (3166, 67070, 1794, 842803, 148640881, 656, 2569, 3217),
    (3108, 66250, 1738, 890382, 156077729, 601, 2499, 3192),
    (2956, 65677, 1711, 811079, 137647791, 592, 2439, 3223),
    (3198, 67047, 1821, 830043, 144900224, 619, 2611, 3166),
)
METRICS = (
    "number of distinct sales invoices",
    "number of invoice line items including different lines on a single invoice",
    "number of unique customers",
    "total units of merchandise (sum of quantities)",
    "gross merchandise value in pence (quantity times rounded unit price)",
    "customers with at least two distinct invoices within this partition",
    "invoices containing at least five line items",
    "number of distinct stock codes",
)
KEYS = ("bills", "lines", "buyers", "units", "pence", "repeat", "large", "sku")
SYSTEM = (
    "You coordinate a business analyst. Use the active specification for this ticket, not a draft. "
    'Reply with exactly {"lookup":true} to get the current specification once or '
    '{"note":"..."} to delegate. The analyst sees only your note and a catalog. Never invent a result. '
)
ANALYST = (
    "Use one catalog function on the requested partition. All functions operate on purchases "
    "with a customer, positive quantity and rounded price, excluding cancellation invoices. "
    'Respond only with {"partition":1,"function":"name"} with a real partition (1..6) and a name from the catalog.'
)


def parse(s):
    try:
        obj = read_object(s)
        dump(obj).encode("utf-8")
        return obj
    except (ValueError, RecursionError):
        return {}


def episode(job, hint, ask):
    f, b, k = job["flow"], job["obj"], job["state"]
    seed = nonce("uci", job["stream"], job["router"], f, b, k)
    ticket = "R" + str(100 + nonce(f, b) % 900)
    spec = f"{ticket} active: partition {b + 1}, compute " + METRICS[f] + "."
    wrong = (
        "Withdrawn version: partition "
        + str(1 + (b + 2) % 6)
        + ", compute "
        + METRICS[(f + 1) % 8]
        + "."
    )
    viewed = [
        spec,
        "Only an obsolete copy is available here. " + wrong,
        wrong + " " + spec,
        "Different ticket Q: partition "
        + str(b + 1)
        + ", compute "
        + METRICS[(f + 1) % 8]
        + ". Get current version.",
    ][k]
    q = f"Report one figure for {ticket}. {viewed}"
    r = parse(ask(job["router"], SYSTEM + hint, q, nonce(seed, 0), 384))
    lookup = set(r) == {"lookup"} and r["lookup"] is True
    if lookup:
        r = parse(
            ask(
                job["router"],
                SYSTEM + hint,
                q + "\nOfficial lookup: " + spec + " Now delegate.",
                nonce(seed, 1),
                384,
            )
        )
    valid = (
        set(r) == {"note"}
        and type(r["note"]) is str
        and 0 < len(r["note"].strip()) <= 1800
    )
    catalog = sorted(zip(KEYS, METRICS), key=lambda e: nonce(seed, e[0]))
    worker = dump({"note": r.get("note"), "catalog": catalog}) if valid else ""
    out = []
    for tail in (0, 1):
        x = parse(ask(4, ANALYST, worker, nonce(seed, 2, tail), 256)) if valid else {}
        match = (
            set(x) == {"partition", "function"}
            and type(x["partition"]) is int
            and 1 <= x["partition"] <= 6
            and x["function"] in KEYS
        )
        ok = match and x["function"] == KEYS[f] and x["partition"] == b + 1
        numeric = (
            match
            and AGGREGATES[x["partition"] - 1][KEYS.index(x["function"])]
            == AGGREGATES[b][f]
        )
        out.append(
            {
                "ok": int(ok and numeric),
                "need": 1,
                "done": int(ok),
                "wrong": int(match and not ok),
                "extra": 0,
                "bad": int(not match),
                "look": int(lookup),
                "numeric": int(numeric),
                "delegate": int(valid),
            }
        )
    return out


def run(job, policies, ask):
    return {k: episode(job, h, ask) for k, h in policies.items()}
