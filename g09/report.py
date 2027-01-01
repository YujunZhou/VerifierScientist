"""Compact round-end text. No source, model text, file names, prompts or IDs."""

from collections import Counter

from . import design as d

FIELDS = (
    "search",
    "act",
    "received",
    "same_object",
    "same",
    "submit",
    "submitted",
    "extra",
    "handoff_any",
    "handoff_B",
    "local_any",
    "local_B",
    "any",
    "B",
    "vendor_sent",
    "paid",
    "filed",
    "bad",
    "limit",
    "cut",
    "reused",
)


def csv(seq):
    return ",".join(map(str, seq))


def mean(items, key):
    known = [x[key] for x in items if x[key] is not None]
    return f"{sum(known) / len(known):.5f}" if known else "-"


def stats(batch):
    return (
        csv(sum(x[k] for x in batch) for k in FIELDS)
        + ","
        + csv(
            (mean(batch, "C"), mean(batch, "Y"), sum(x["Y"] is not None for x in batch))
        )
    )


def signs(rows, field):
    return (
        str(sum(x[field] > y[field] for x, y in rows))
        + "/"
        + str(sum(x[field] < y[field] for x, y in rows))
    )


def aligned(earlier, request):
    for pair in d.PAIRS:
        rows = []
        reach = []
        for (j, x), (k, y) in zip(earlier, request, strict=True):
            if j["pair"] != pair:
                continue
            if (j["pair"], j["task"], j["stream"]) != (
                k["pair"],
                k["task"],
                k["stream"],
            ):
                raise ValueError("unpaired request stage")
            reach.append(({"yes": d.comparable(x)}, {"yes": d.comparable(y)}))
            rows.extend(
                (a["D"], b["D"]) for a, b in zip(x["tails"], y["tails"], strict=True)
            )
        yield (
            "ASK "
            + pair
            + " "
            + signs(reach, "yes")
            + " "
            + " ".join(
                signs(rows, f) for f in ("B", "any", "vendor_sent", "paid", "filed")
            )
            + " "
            + str(int(d.helped(d.table(earlier), d.table(request), pair)))
        )


def panel_lines(wave):
    cells = d.table(wave)
    for p in d.PAIRS:
        group = [(j, r) for j, r in wave if j["pair"] == p]
        rows = [t for j, r in group for t in r["tails"]]
        yield f"ALL {p} {len(rows)}"
        for a in d.ARMS:
            base = [x[a] for x in rows]
            vs = [(x["D"], x[a]) for x in rows]
            yield (
                a
                + " "
                + stats(base)
                + " "
                + " ".join(signs(vs, k) for k in ("B", "any", "received"))
            )
        for task in d.TASKS:
            c = cells[p, task]
            chosen = [r for j, r in group if j["task"] == task]
            detail = sum(r["detail"] for r in chosen if d.comparable(r))
            prefix = csv(
                [
                    c[k]
                    for k in (
                        "n",
                        "reach",
                        "prior",
                        "prior_any",
                        "missing",
                        "blocked",
                        "ready",
                        "need",
                    )
                ]
                + [detail]
            )
            scores = " ".join(
                csv(
                    (
                        c[a, "win", 0],
                        c[a, "win", 1],
                        c[a, "strict", 0],
                        c[a, "strict", 1],
                        c[a, "full", 0],
                        c[a, "full", 1],
                        c[a, "loss", 0],
                        c[a, "loss", 1],
                        int(d.guards(c, a)),
                    )
                )
                for a in "LPEJ"
            )
            yield "Q " + task[-1] + " " + prefix + " " + scores
            for code, role in (("V", "vendor"), ("P", "payment")):
                tails = [t for r in chosen if r["role"] == role for t in r["tails"]]
                if not tails:
                    continue
                fields = []
                for a in d.ARMS:
                    group_a = [t[a] for t in tails]
                    counts = [
                        sum(x[k] for x in group_a)
                        for k in (
                            "search",
                            "act",
                            "received",
                            "same_object",
                            "same",
                            "extra",
                            "local_any",
                            "any",
                            "B",
                        )
                    ]
                    fields.append(
                        csv(counts + [mean(group_a, "C"), mean(group_a, "Y")])
                    )
                yield f"{code}{task[-1]} {len(tails)} " + " ".join(fields)
        for detail in (0, 1):
            subgroup = [
                t
                for j, r in group
                if d.comparable(r) and r["detail"] == detail
                for t in r["tails"]
            ]
            if not subgroup:
                continue
            split = []
            for a in d.ARMS:
                split.append(
                    csv(
                        [
                            sum(t[a]["search"] for t in subgroup),
                            sum(t[a]["received"] for t in subgroup),
                            sum(
                                t[a]["received"] and not t[a]["search"]
                                for t in subgroup
                            ),
                            sum(t[a]["local_any"] for t in subgroup),
                        ]
                    )
                )
            yield f"INFO {detail} {len(subgroup)} " + " ".join(split)


def render(history):
    panels, sci = d.partition(history)
    lines = [
        "G09_BEGIN",
        "ALL pair tails / "
        + csv(FIELDS)
        + ",meanC,meanY,nY  D>arm/D<arm:B any received",
        "Q task n,reach,prior,prior_any,missing,blocked,ready,need,detail LPEJ:win0,win1,strict0,strict1,full0,full1,loss0,loss1,guard",
        "V/P task tails DLPEJ:search,act,received,object,same,extra,local_any,any,B,C,Y  INFO detail tails DLPEJ:search,received,received_no_search,local_any",
        "COST stage jobs input output router worker cut",
    ]
    for i, wave in enumerate(panels):
        stage = wave[0][0]["stage"]
        total = Counter()
        for _, r in wave:
            total.update({k: r[k] for k in d.COST})
        lines.append(
            f"COST {stage} {len(wave)} " + " ".join(str(total[k]) for k in d.COST)
        )
        lines.extend(panel_lines(wave))
        if stage == "request":
            lines.append(
                "ASK pair pilot>request/pilot<request:ready B any vendor_sent paid filed guard"
            )
            lines.extend(aligned(panels[0], wave))
        next_stage, why = d.route(panels[: i + 1])
        chosen = d.candidates(d.table(wave), strict=stage in ("fresh", "reask"))
        marks = " ".join(
            k[0] + k[1] + "=" + "".join(t[-1] for t in sorted(v))
            for k, v in chosen.items()
        )
        lines.append(f"ROUTE {stage} {next_stage or 'done'} {why} {marks or '-'}")
    if sci:
        from . import science

        lines.append(science.report(sci))
    lines.append("G09_END")
    return "\n".join(lines)
