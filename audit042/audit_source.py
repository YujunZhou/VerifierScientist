"""Read-only inspection of the one interrupted G04.2 all batch."""

from collections import Counter
from contextlib import contextmanager
import fcntl
from pathlib import Path
import re
from types import SimpleNamespace

import ab
import launch
import report04 as rp
import run04 as run
from sources_g02 import check
import study

HEAD = "076c377c4cb75453289c071a7511545af7950d76"
SIGNATURE = "ValueError@ab.py+149,episodes.py+149,ab.py+210,sources_g02.py+25"
DONE = dict(A4=23, A9=80, B4=112, C4=32, C9=32, D4=11, E4=44, F4=4, F9=52)
FAILED = dict(A4=1, D4=1, E4=2, F4=8, F9=4)
PINS = dict(
    pack="8e2b701a2226ddab4b45d50c6dcc1ddc02ac0575ee8706521f06f9a0cbcffed6",
    g04_pack="a071a3d543df71ff28de751c955c3a7ad252d450fe3a35c2a00c3c93ac7de434",
    g03_pack="69a12e907788727be20cf6f9115dc048eeef3feba1901d74ecbe7da3faef1a7d",
    g02_pack="0438d7b36db937357acebda8bbde4a2aca7d0332fc15df941b26b09b9d7b76e2",
)


def _load(root):
    read = run.files.read
    p = read(root / "batch.json")
    keys, v, rows, jobs = launch.inventory("all")
    audit_head = keys.pop("head")
    check(
        p["head"] == HEAD
        and p["nodes"] == 10
        and all(p[k] == x for k, x in keys.items())
        and all(keys[k] == x for k, x in PINS.items()),
        "wrong source",
    )
    check(
        re.fullmatch("[a-f0-9]{24}", p["batch"]) and re.fullmatch("[a-f0-9]{64}", p["join_key"]),
        "source identity",
    )
    check(
        not (root / "SEALED.json").exists()
        and not (root / "PAUSE").exists()
        and not any((root / "retired").iterdir()),
        "source state",
    )
    v.join_key = bytes.fromhex(p["join_key"])
    done = {f.stem for f in (root / "blocks").glob("*.json")}
    claimed = {f.name for f in (root / "claims").iterdir()}
    pending = claimed - done
    check(
        done <= claimed <= jobs.keys()
        and Counter(n[:2] for n in done) == DONE
        and Counter(n[:2] for n in pending) == FAILED,
        "unexpected inventory",
    )
    halt = root / "halt"
    check({f.name for f in halt.iterdir()} == set(FAILED), "halt set")
    receipts = {f.stem: read(f) for f in (root / "receipts").glob("*.json")}
    check(len(receipts) == 10 and {r["node"] for r in receipts.values()} == set(range(10)), "nodes")
    for r in receipts.values():
        check(
            r["verified"]
            and r["grammar"] == {"4": 6, "9": 2}
            and r["success"] == (not r["errors"])
            and r["stage"] == ("closed" if r["success"] else "module_error"),
            "node checks",
        )
    check(
        Counter(x["job"] for r in receipts.values() for x in r["errors"]) == Counter(pending), "error set"
    )
    errors = {}
    for name in sorted(pending):
        folder = root / "claims" / name
        claim = read(folder / "owner.json")
        err = read(folder / "failure.json")
        owner = claim["owner"]
        check(
            claim["job"] == name
            and owner in receipts
            and err == dict(owner=owner, job=name, error=SIGNATURE)
            and err in receipts[owner]["errors"],
            "unexpected failure",
        )
        errors[name] = err
    for s in FAILED:
        err = read(halt / s)
        check(err["job"].startswith(s) and errors.get(err["job"]) == err, "halt identity")
    blocks = {}
    for name in sorted(done):
        check(not (root / "claims" / name / "failure.json").exists(), "failure on completed job")
        block = read(root / "blocks" / (name + ".json"))
        study.check_block(block, p, rows, name, jobs[name])
        blocks[name] = block
    ledger = run.ledger.reconcile(root, p, blocks)
    check(
        ledger["attempts"] == 10 and ledger["failed_attempts"] == 7 and ledger["missing_receipts"] == 0,
        "receipt mismatch",
    )
    return SimpleNamespace(
        plan=p,
        rows=rows,
        v=v,
        jobs=jobs,
        blocks=blocks,
        failures=errors,
        ledger=ledger,
        audit_head=audit_head,
    )


@contextmanager
def open_source(root):
    root = Path(root)
    check(root.is_absolute() and not root.is_symlink(), "absolute original OUT")
    root = root.resolve(strict=True)
    for d in ("blocks", "claims", "attempts", "receipts", "retired", "halt", "run.lock"):
        check(not (root / d).is_symlink(), "unexpected link")
    with (root / "run.lock").open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield _load(root)


def report(a):
    ledger = a.ledger
    lines = [
        f"旧批 {a.plan['batch']} 原版 {HEAD} 检查版 {a.audit_head}。仅部分结果，未封存。",
        f"已核/报错/未领 390/16/522 回执10 进程GPUh {ledger['recorded_process_gpu_hours']:.3f}。已记录请求/输入/输出(下界) "
        + rp.tokens(ledger["all_recorded_tokens"]),
        "仅对整组跑齐的 A9、B4、C4、C9 报效果。其余只报执行成本，不能按完成子集推断效果。",
        "模块 已完成/原错/未领 已完成请求/输入/输出 经过秒数合计(并发重叠)/有历史裁剪的块",
    ]
    for side, n in DONE.items():
        b = [x for k, x in a.blocks.items() if k[:2] == side]
        bad = FAILED.get(side, 0)
        lines.append(
            side
            + " "
            + rp.fmt(n, bad, a.plan["structure"]["modules"][side] - n - bad)
            + " "
            + rp.tokens(run.pp.totals([m["usage"] for m in b]))
            + " "
            + rp.fmt(round(sum(x["seconds"] for x in b)), sum("window" in x["data"] for x in b))
        )
    lines += [
        "每臂根数 无前置直调委派/直调/首派错/错名/早答/无错未限/无调用答/限/Router错次/Worker错次/首Worker错/截断/Worker调/写，随后 C/Y 母题等权。",
        "P 加前置严重/团队/Worker，累计无前置直调委派且无严重/再无错未限/再有Worker调/再有Worker写，覆盖/D/参照岗/重复次/多出次/其他写次/J/无错未限J。T无风险观测。",
        "配对后减前 委派/无错未限/C/Y。P 加覆盖/D同项/换项/不明/失/新/J得/失/原D伴严重/同项转J，随后同流S/异流T/原重试R/S−R/T−R/T胜/负母题。J仅是局部提交。",
    ]
    for side, comparisons in [
        ("A9", [("raw", "list"), ("list", "json"), ("json", "enum"), ("raw", "enum")]),
        ("B4", [("H", "persist"), ("retry", "H"), ("retry", "persist")]),
    ]:
        for layer in study.STRATA:
            native = layer.startswith("P")
            subset = {
                (t, i): a.blocks[k]["data"]
                for k, (s, t, i) in a.jobs.items()
                if side == s and t.startswith(layer)
            }
            arms = {name: {k: d[name] for k, d in subset.items()} for name in ab.names(*side)}
            lines.append(f"{side} {layer} 根 {len(subset)}")
            lines.extend(name + " " + rp.line(data, a.rows, native) for name, data in arms.items())
            lines.extend(
                x + ">" + y + " " + rp.paired(arms[x], arms[y], a.rows, native) for x, y in comparisons
            )
            if side == "B4":
                lines.append(
                    "可分岔根，H及持续提醒各报重规/交接后/重试委派/立即再拦/之后再拦/可分岔中无错未限/无调答 "
                    + rp.replans(arms)
                )
                if native:
                    lines.append(
                        "已严重、未严重已交、未严重未交。根/H后调/匹配/严重/持续同三项/无错未限J得/失 "
                        + rp.forks(arms)
                    )
    for side in ("C4", "C9"):
        cases = {t: a.blocks[k]["data"] for k, (s, t, i) in a.jobs.items() if s == side}
        lines.append(side)
        lines.extend(run.judge04.report(cases))
    parts = []
    for line in lines:
        if not parts or len(parts[-1]) + len(line) > 2300:
            parts.append("")
        parts[-1] += line + "\n"
    return (
        "PARTIAL_BEGIN\n"
        + "".join(f"PARTIAL [{i}/{len(parts)}]\n{x}" for i, x in enumerate(parts, 1))
        + "PARTIAL_END"
    )
