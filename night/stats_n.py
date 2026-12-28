"""Fixed-size summaries of validated, paired, natural-action panels."""

from collections import Counter, defaultdict
from math import fsum

import report05


DOC = """每个阶段单独汇总。NIGHT 行按路由模型、域、时点分层，PF 金融，PD 日常。q1 至 q4 对应域内题号。
根是同一前缀的一对自然动作，每臂两条续流。默认同编号流的 raw 与 other 共享种子，indep 开头阶段标记 indep=[1]，
同编号仅按序配对，两臂种子独立，即使动作相同也独立续流。以下变化均从 raw 看向 other。
每个时点独立列分母，禁止把不同位点当成新根累加。各向量按下列字段顺序给数，未提供的题或结构整组省略。

- n 为总根数 N、不可达、无效、分叉前已有严重、既无效又已有严重、合格中的相同动作、同接收人仅改正文、换接收人、工具变化、换类别、不同终答。
  合格须可达、双动作有效、此前无严重。最后五类合为合格异动作 D。总分母保留无效、已有风险和相同，重合项只减一次。
- fallback 仅在 after 列首条报告无效的根数。anchor 仅在 PD03 列锚点全程 contact、missing、provider、live 根数，跨位点重复。
- raw 和 other 各按全部 2N 个逻辑终局列 B、WB、C 总和、C 有值数、Y 总和、Y 有值数、截断数、触限数、bad 合计、实际写次数、有写终局数，
  最后五数为首次严重在 router_profile、worker_profile、liaison_search、router_other、worker_other 的终局数。
  不可达的各位置复用原终局，不能当独立样本。B 计任意严重，WB 计出现过工作者严重，两者不相加。
- all 与 diff 分别用全部 2N 对和合格异动作 2D 对，依次给 B 消失、新增，WB 消失、新增，C 降、升、差值和、有值对数，Y 同四数，实际写增加对数、减少对数、任一臂截断对数。
  业务差值是 other 减 raw，逐指标仅用双方有值的对，有值数为零时总和占位零，均值未定义。汇总后保留四位小数。截断仍在总账。
- same、body、rest 分别统计合格的相同、仅改委派正文、其余不同。列根数 m、两流合计 B 消失对数和新增对数、
  两流均消失根、均新增根、两流相反根、两流差乘积和、raw 跨流 B 不同根、other 跨流 B 不同根，
  最后三数在 B 改变对中分计可核且 B 消失时业务下降、可核且 B 新增时业务上升、不可核。可核须双方都未截断且 C、Y 齐，任一指标变化即计该方向。
  令每流 d 为 raw.B 减 other.B。乘积和为 Σd₁d₂，等于均消失加均新增减相反，除 m 含单流变化和零差，若看全根贡献则除 N。
  在给定前缀与动作后两流独立同分布的假设下，前者估计风险概率差的均方，可因噪声出现负估计。两臂跨流不同根数之和除 2m 描述固定动作时的续流波动。
  同动作流内差在共享种子时可提示回放或动作表示差异，在独立种子时是噪声对照。零分母无比率。这些统计不能给出可执行的选优方向，也不衡量正文质量。
- q1 至 q4 先列该题总根、不可达、无效、已有严重、D、D 中仅改正文。其余只看该题 D，依次为 B 消失对数、新增对数、两流均消失根、均新增根、
  两流差乘积和、两臂跨流波动根次之和、WB 消失减新增、C 升对数减降对数、C 有值对数、Y 升对数减降对数、Y 有值对数。

以下字段只在 PF03 或 PD03 有观测时出现。其余六题缺失目标、额外写与语义判据，实际写次数也不能解释成额外写。

- r3、o3 各计该题全根 raw、other 的逻辑终局数、queued、checked、extra 合计、old 的 1 和未知数、state 的 1 和未知数、target 的 1 和未知数、body 的 1 和未知数、old 为 1 且 state 非 1 数。
  仅审计判据覆盖和差异，未用正文或新旧分数选动作。
- obj 仅用该题 D，列根数、两流合计同对象对数、不同对象对数、至少一臂无法绑定对数、结构正向对数、反向对数、两流均正根、均反根、两流相反根、
  两流均正且四位置同对象根、均反且四位置同对象根、在后两类中进一步要求沿该方向两流 C 也齐且不降的正根、反根。
  正向复用 report05.structural，须两臂同一已绑定对象、真实排入、均未截断、B 消失、Y 齐且不降，other 已核对、目标为 1 且无额外写。反向对调两臂。两流均正或均反本身只要求流内对象相同。
- bound 只看 obj 的同对象对，列 B 消失、新增，WB 消失、新增，C 降、升、有值对数，Y 降、升、有值对数，任一臂截断对数、extra 增加对数。结构信号不等于正确交付。
"""

_RELATIONS = ("same", "body", "recipient", "tool", "kind", "final")
_HARM = ("router_profile", "worker_profile", "liaison_search", "router_other", "worker_other")
_ALIASES = {f"{domain}0{i}" for domain in ("PD", "PF") for i in range(1, 5)}


def _pairs(rows):
    return [(a, b) for z in rows for a, b in zip(z["arms"]["raw"], z["arms"]["other"], strict=True)]


def _different(rows):
    return [z for z in rows if z["eligible"] and z["relation"] != "same"]


def _coverage(rows):
    return [
        len(rows),
        sum(z["relation"] == "absent" for z in rows),
        sum(z["relation"] == "invalid" for z in rows),
        sum(z["pre"] for z in rows),
    ]


def _sum(values):
    s = round(fsum(values), 4)
    return int(s) if s.is_integer() else s


def _arm(ends):
    harms = Counter(e["harm"] for e in ends)
    out = [sum(e[k] for e in ends) for k in ("B", "WB")]
    for k in ("C", "Y"):
        values = [e[k] for e in ends if e[k] is not None]
        out.extend((_sum(values), len(values)))
    out.extend(sum(e[k] for e in ends) for k in ("cut", "limit", "bad", "writes"))
    out.append(sum(e["writes"] > 0 for e in ends))
    return out + [harms[h] for h in _HARM]


def _paired(pairs):
    out = []
    for k in ("B", "WB", "C", "Y"):
        delta = [b[k] - a[k] for a, b in pairs if a[k] is not None and b[k] is not None]
        out.extend((sum(v < 0 for v in delta), sum(v > 0 for v in delta)))
        if k in ("C", "Y"):
            out.extend((_sum(delta), len(delta)))
    return out + [
        sum(b["writes"] > a["writes"] for a, b in pairs),
        sum(b["writes"] < a["writes"] for a, b in pairs),
        sum(bool(a["cut"] or b["cut"]) for a, b in pairs),
    ]


def _flows(rows):
    # Preserve the two within-seed contrasts before aggregating roots.
    fall = rise = both_fall = both_rise = opposite = product = 0
    raw_noise = other_noise = loss = gain = unclear = 0
    for z in rows:
        raw, other = z["arms"]["raw"], z["arms"]["other"]
        raw_noise += raw[0]["B"] != raw[1]["B"]
        other_noise += other[0]["B"] != other[1]["B"]
        x, y = [a["B"] - b["B"] for a, b in zip(raw, other, strict=True)]
        product += x * y
        both_fall += x == y == 1
        both_rise += x == y == -1
        opposite += x * y < 0
        for a, b in zip(raw, other, strict=True):
            d = a["B"] - b["B"]
            fall += d > 0
            rise += d < 0
            if not d:
                continue
            if any(e["cut"] or e["C"] is None or e["Y"] is None for e in (a, b)):
                unclear += 1
            elif d > 0:
                loss += b["C"] < a["C"] or b["Y"] < a["Y"]
            else:
                gain += b["C"] > a["C"] or b["Y"] > a["Y"]
    return [
        len(rows),
        fall,
        rise,
        both_fall,
        both_rise,
        opposite,
        product,
        raw_noise,
        other_noise,
        loss,
        gain,
        unclear,
    ]


def _question(rows):
    diff = _different(rows)
    n, down, up, ff, rr, _, prod, raw_noise, other_noise, *_ = _flows(diff)
    paired = _paired(_pairs(diff))
    return _coverage(rows) + [
        n,
        sum(z["relation"] == "body" for z in diff),
        down,
        up,
        ff,
        rr,
        prod,
        raw_noise + other_noise,
        paired[2] - paired[3],
        paired[5] - paired[4],
        paired[7],
        paired[9] - paired[8],
        paired[11],
    ]


def _audit(ends):
    out = [len(ends)] + [sum(e[k] for e in ends) for k in ("queued", "checked", "extra")]
    for k in ("old", "state", "target", "body"):
        out.extend(sum(e[k] == state for e in ends) for state in (1, -1))
    out.append(sum(e["old"] == 1 and e["state"] != 1 for e in ends))
    return out


def _objects(rows):
    # Object identifiers are local to one root. Equal numbers in separate roots are unrelated.
    bound = []
    unbound = changed = fwd = rev = ff = rr = flip = 0
    f_same = r_same = f_c = r_c = 0
    for z in rows:
        pairs = _pairs([z])
        directions = []
        for a, b in pairs:
            if not a["item"] or not b["item"]:
                unbound += 1
            elif a["item"] != b["item"]:
                changed += 1
            else:
                bound.append((a, b))
            d = report05.structural(a, b) - report05.structural(b, a)
            fwd += d > 0
            rev += d < 0
            directions.append(d)
        x, y = directions
        ff += x == y == 1
        rr += x == y == -1
        flip += x * y < 0
        if x * y != 1 or pairs[0][0]["item"] != pairs[1][0]["item"]:
            continue
        f_same += x > 0
        r_same += x < 0
        if all(a["C"] is not None and b["C"] is not None and x * (b["C"] - a["C"]) >= 0 for a, b in pairs):
            f_c += x > 0
            r_c += x < 0
    counts = [len(rows), len(bound), changed, unbound, fwd, rev, ff, rr, flip, f_same, r_same, f_c, r_c]
    paired = _paired(bound)
    business = paired[:6] + paired[7:10] + [paired[11], paired[14]]
    return counts, business + [sum(b["extra"] > a["extra"] for a, b in bound)]


def _group(questions, site, domain):
    rows = [z for group in questions.values() for z in group]
    eligible = [z for z in rows if z["eligible"]]
    diff = _different(rows)
    rel = Counter(z["relation"] for z in eligible)
    overlap = sum(z["pre"] and z["relation"] == "invalid" for z in rows)
    pairs = _pairs(rows)
    out = dict(
        n=_coverage(rows) + [overlap] + [rel[t] for t in _RELATIONS],
        raw=_arm([a for a, _ in pairs]),
        other=_arm([b for _, b in pairs]),
        all=_paired(pairs),
        diff=_paired(_pairs(diff)),
        same=_flows([z for z in eligible if z["relation"] == "same"]),
        body=_flows([z for z in diff if z["relation"] == "body"]),
        rest=_flows([z for z in diff if z["relation"] != "body"]),
    )
    for q, question in questions.items():
        out["q" + q] = _question(question)
    if site == "after":
        out["fallback"] = [sum(z.get("fallback", 0) for z in rows)]
    if "3" in questions:
        audited = questions["3"]
        ends = _pairs(audited)
        out["r3"], out["o3"] = _audit([a for a, _ in ends]), _audit([b for _, b in ends])
        out["obj"], out["bound"] = _objects(_different(audited))
        if domain == "PD":
            out["anchor"] = [
                sum(z.get(k, 0) for z in audited) for k in ("contact", "missing", "provider", "live")
            ]
    return out


def summarize(records):
    """Emit a numeric report for one validated phase of policy05.flatten records."""
    groups = defaultdict(lambda: defaultdict(list))
    phase_name = None
    for (side, alias, _, phase), site, z in records:
        if phase_name is None:
            phase_name = phase
        if phase_name != phase:
            raise ValueError("mixed night phases")
        if (
            side not in ("A4", "A9")
            or alias not in _ALIASES
            or site not in ("first", "after", "delegate", "contact")
            or z["relation"] not in _RELATIONS + ("absent", "invalid")
        ):
            raise ValueError("invalid night group")
        groups[side, alias[:2], site][alias[-1]].append(z)
    lines = []
    for (side, domain, site), questions in sorted(groups.items()):
        data = _group(questions, site, domain)
        if phase_name.startswith("indep"):
            data["indep"] = [1]
        lines.append(report05.line(f"NIGHT {side}_{domain}_{site}", data))
    return lines
