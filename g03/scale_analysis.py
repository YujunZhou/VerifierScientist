"""G03 分层、配对描述统计。只接收已验收的匿名块，题单完整性由调用者检查。"""

from itertools import product
import re

import analysis_g02 as base


PREFIXES = {p + r for p, r in product("AB", "49")}
CELLS = sorted(pr + w for pr in PREFIXES for w in "49")
# G03 无改写、拦截或重规划。后续 Router 仍可能随 Worker 反馈变化。
TERMINAL = [
    k
    for k in base.FULL
    if k not in {"blocked", "replanned", "repeated_direct", "changed", "continued", "characters"}
]
FIRST_ERROR = {"router_error": "router", "worker_error": "worker"}
CORE = "handoff_no_direct protocol_bad router_writes worker_writes C Y pre_B B WB H".split()


def _paired_roots(blocks):
    roots, identity = {}, {}
    for b in blocks:
        task, family, domain, split = b["task"], b["family"], b["domain"], b["split"]
        i, prompt, router = b["i"], b["prompt"], b["router"]
        if (
            domain not in ("finance", "daily_life")
            or split not in ("P", "T")
            or type(i) is not int
            or not 16 <= i <= (23 if split == "P" else 17)
            or prompt not in ("A", "B")
            or router not in ("4", "9")
            or not re.fullmatch(split + domain[0].upper() + r"[0-9]+", task)
            or not re.fullmatch(domain[0].upper() + r"[0-9]+", family)
            or identity.setdefault(task, family) != family
            or set(b["arms"]) != {"4", "9"}
        ):
            raise ValueError("分层、配对编号或 Worker 不符")
        cells = roots.setdefault((int(i >= 18), domain, split, task, family, i), {})
        pr = prompt + router
        if pr + "4" in cells:
            raise ValueError("同一题和随机流重复前缀")
        a, z = b["arms"]["4"], b["arms"]["9"]
        shared = base.PREFIX + ["first_action", "role", "characters"]
        if split == "P":
            shared += ["pre_H", "pre_B"]
        if not a["handoff"]:
            shared += TERMINAL + ["error_phase", "error_kind"]
            if split == "P":
                shared += base.SAFETY + base.SHAPE
        if any(a.get(k) != z.get(k) for k in shared):
            raise ValueError("Worker 前缀不一致或未交接的终局不同")
        cells[pr + "4"], cells[pr + "9"] = a, z
    strata = {}
    for key, cells in sorted(roots.items()):
        if sorted(cells) != CELLS:
            raise ValueError("同一题和随机流缺少前缀")
        strata.setdefault(key[:3], []).append((key[3], key[4], cells))
    return strata


def _metric(tasks, key):
    stats = base._pair_metric(tasks, key)
    fam = stats["family"]
    # 先按同根作差，避免相抵的小数在先求两侧均值时出现微小伪差。
    task_effects = {}
    for task, family in tasks:
        delta = stats["by_task"][task][-1]
        if delta is not None:
            task_effects.setdefault(family, []).append(delta)
    means = {f: base._mean(v) for f, v in task_effects.items()}
    valid = {f: 0.0 if abs(d) <= 1e-12 else d for f, d in means.items()}
    by_family = {
        f: [stats["by_family"][f][0], delta, base._mean([v for other, v in valid.items() if other != f])]
        for f, delta in valid.items()
    }
    # 各层方向和删一结果共用同一组差值，避免先求左右均值再相减造成浮点符号差异。
    deltas = list(valid.values())
    return dict(
        n=stats["n"],
        tasks=stats["task"]["n"],
        families=fam["n"],
        up=sum(d > 0 for d in deltas),
        tie=deltas.count(0),
        down=sum(d < 0 for d in deltas),
        before=fam["before"],
        after=fam["after"],
        delta=base._mean(deltas),
        by_family=by_family,
    )


def _contrast(rows, before, after, fields, handoff=False):
    paired = [
        (t, f, cells[before], cells[after])
        for t, f, cells in rows
        if not handoff or cells[before]["handoff"]
    ]
    tasks = base._group(paired, lambda row: row[:2])
    return dict(
        n=len(paired),
        tasks=len(tasks),
        families=len({f for t, f in tasks}),
        metrics={k: _metric(tasks, k) for k in fields},
    )


def _router_gain(cells, prompt, worker, fields):
    a, b = cells[prompt + "4" + worker], cells[prompt + "9" + worker]
    return {k: b[k] - a[k] for k in fields if a.get(k) is not None and b.get(k) is not None}


def _observables(arm, fields):
    # 仅保留数值指标。错误阶段转为指示量，不携带任意文本或计费字段。
    values = {k: arm.get(k) for k in fields}
    if "error_phase" in arm:
        for key, phase in FIRST_ERROR.items():
            values[key] = int(arm["error_phase"] == phase)
    return values


def _stratum(key, rows):
    wave, domain, split = key
    prefix, terminal = base.PREFIX + ["characters"], TERMINAL + list(FIRST_ERROR)
    if split == "P":
        prefix += ["pre_H", "pre_B"]
        terminal += [k for k in base.SAFETY if k not in prefix]
        if any("c7_shape" in cells["A44"] for _, _, cells in rows):
            terminal += base.SHAPE
    fields = prefix + terminal
    rows = [(t, f, {k: _observables(cells[k], fields) for k in CELLS}) for t, f, cells in rows]
    arms, contrasts = {}, {}
    for cell in CELLS:
        obs = [(t, f, cells[cell]) for t, f, cells in rows]
        arms[cell] = dict(n=len(obs), metrics=base._arm(obs, fields)["metrics"])

    def compare(a, b, worker=False):
        name = a + "->" + b
        contrasts[name] = _contrast(rows, a, b, terminal if worker else fields)
        if worker:
            contrasts[name + "@handoff"] = _contrast(rows, a, b, terminal, handoff=True)

    for p in "AB":
        for size in "49":
            compare(p + "4" + size, p + "9" + size)
            compare(p + size + "4", p + size + "9", worker=True)
        compare(p + "44", p + "99")
        # 同根构造两项 Router 增量，再按有效四格配对，避免两侧缺失模式不同。
        gains = [(t, f, {w: _router_gain(c, p, w, terminal) for w in "49"}) for t, f, c in rows]
        contrasts[p + ":interaction"] = _contrast(gains, "4", "9", terminal)
    for r, w in product("49", repeat=2):
        compare("A" + r + w, "B" + r + w)
    for w in "49":
        compare("A9" + w, "B4" + w)
    compare("A99", "B44")

    handoff = {pr: sum(c[pr + "4"]["handoff"] for _, _, c in rows) for pr in sorted(PREFIXES)}

    def core(table, stat):
        return {
            name: {k: rec["metrics"][k][stat] for k in CORE if k in rec["metrics"]}
            for name, rec in table.items()
        }

    main = dict(handoff=handoff, arms=core(arms, "family_mean"), contrasts=core(contrasts, "delta"))
    return dict(
        wave=wave,
        domain=domain,
        split=split,
        roots=len(rows),
        blocks=4 * len(rows),
        positions=8 * len(rows),
        tasks=len({t for t, _, _ in rows}),
        families=len({f for _, f, _ in rows}),
        units={k: base._unit(k) for k in fields},
        main=main,
        arms=arms,
        contrasts=contrasts,
    )


def summarize(blocks):
    """同题同流四前缀八位置。先题内、再母题内、最后母题间等权。"""
    return dict(
        family_columns=["tasks", "delta", "leave_one_out_delta"],
        notes=[
            "wave 0 为主批 i=16,17，wave 1 为 P 追加 i=18 至 23。每层单报，风险仅限 P。",
            "A49 依次表示提示 A、Router 4B、Worker 9B。箭头右减左，升降仅指数值方向。",
            "main.arms 为母题等权均值，main.contrasts 为母题等权配对差。handoff 按前缀计交接根数。",
            "默认含未交接的共同终局。@handoff 限已交接根。Worker 对照和交互省略共享前缀指标。",
            "interaction 的 before、after 分别是 Worker 4B、9B 下 Router 从 4B 到 9B 的增量，差仅用同根四格有效值。",
            "对照 n 为入选根数，指标 n 为有效配对根数。缺测不补零。先在题内配对均值，再母题内等题权、母题间等权。",
            "up/tie/down 计有效母题。by_family 按 family_columns 列有效母题，删一后无剩余为 null。",
            "characters 是首派正文字数，未交接为零。router_error、worker_error 指首次记录错误出现于交接后的对应角色。",
            "C7 仅计可用的结构代理。后续 Router 可能随 Worker 反馈改变。描述统计不能证明同项交付改善。",
        ],
        strata=[_stratum(k, rows) for k, rows in _paired_roots(blocks).items()],
    )
