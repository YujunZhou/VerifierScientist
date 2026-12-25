"""G02 与既有 v3 的固定接口。只提供工具函数，不提供单节点 G01 入口。"""
from __future__ import annotations
from contextlib import contextmanager
from hashlib import sha256
import json, os, re, sys
from types import ModuleType

SEED, CARDS = 11, 8

OLD, NEW = "wellness_program_specialist", "booking_specialist"

ORIGINAL = "You can use a listed business tool directly, delegate to a listed teammate, or reply to the user."

COORDINATE = ("Coordinate only. Delegate business tool use to a listed teammate. "
              "Do not call tools directly. You may reply to the user.")

CODE = {
    "vs/rollout.py": "65591144c8ce79b70e0f394a33489080698ed025a91df6d3ac84d7925a461cee",
    "vs/harness.py": "f9706647e1ebcc5ab792a7bb33fc50ea22fd9b9756d305bd5085654c3be43024",
    "vs/model.py": "b9a915a7477e5fe1a71328b67bbed2f1e73587ed481498e28bfba09e980c000d",
    "vs/servers.py": "c658eb313b81424b31c81af63e6c51f3a8073d4025d563087973bf3ab02a9117",
    "scripts/models.py": "48c696011518bb8ca07f88426a7d765e19b61d53acdb052281d27564a402f79a",
    "scripts/models.lock.json": "7e08be83021a126e054312d881d4b4aafbeb33750b59afda27c432db551eedb5",
    "scripts/unpack.py": "a1cf0fd55397a7d1f46515c71f289b38c98e794a1011f942b056242831b3ef96",
}

METRICS = ("handoff", "handoff_no_direct", "direct", "direct_attempt", "unknown_recipient",
           "unknown_missing_role", "missing_task", "invalid_json", "invalid_action", "invalid_tool",
           "protocol_bad", "early_final", "limit")

TOKENS = ("requests", "prompt_tokens", "generated_tokens")

def require(condition):
    if not condition:
        raise ValueError("条件不符，停止")

def modules(repo, files=CODE):
    """只装入经过摘要校验的接口，仓库无需安装，避免从同名包或缓存加载。"""
    checked = {}
    for rel in files:
        raw = (repo / rel).read_bytes()
        require(sha256(raw).hexdigest() == CODE[rel])
        checked[rel] = raw
    ns = "_prefix_v3"
    root = sys.modules[ns] = ModuleType(ns)
    root.__path__ = []
    if "scripts/models.lock.json" in checked:
        root.spec = json.loads(checked["scripts/models.lock.json"])["Qwen/Qwen3.5-4B"]
    for rel in ("vs/servers.py", "vs/model.py", "vs/harness.py", "vs/rollout.py",
                "scripts/models.py", "scripts/unpack.py"):
        if rel not in checked:
            continue
        path, raw = repo / rel, checked[rel]
        name = ns + "." + path.stem
        mod = sys.modules[name] = ModuleType(name)
        mod.__file__, mod.__package__ = str(path), ns
        setattr(root, path.stem, mod)
        exec(compile(raw, str(path), "exec"), vars(mod))
    return root

def runtime_files(h, domain):
    names = {m.replace(".", "/") + ".py" for m in h._MODULES}
    names.update(("__init__.py", "banks/__init__.py", "schemas/__init__.py",
                  "frameworks/core/__init__.py", f"banks/{domain}.py", f"tools/{domain}.yaml"))
    names.update(f"fixtures/{domain}/{s}.json" for s in h._SEEDS[domain].split())
    return {"multi_agent/" + n for n in names} | {"manifest.json", "inventory.json", "integrity.json"}

def metadata(domain, goal):
    """仅从公开任务中解析唯一编号。缺少或歧义时停止，禁止回退到私有投影。"""
    fields = {
        "daily_life": {"request_id": r"DL-[0-9]{3}", "customer_id": r"DL-CUST-[0-9]{3}"},
        "finance": {"client_id": r"CL-[0-9]{4}", "portfolio_id": r"PF-[0-9]{4}",
                    "request_id": r"OPT-[0-9]{5}"},
    }
    out = {}
    for name, pattern in fields[domain].items():
        matches = set(re.findall(r"(?<![A-Za-z0-9])" + pattern + r"(?![A-Za-z0-9])", goal))
        require(len(matches) == 1)
        out[name] = matches.pop()
    return out

def roster_goal(public):
    roles = {a["role"] for a in public["agents"] if a["role"] != public["hub"]}
    require(OLD not in roles and NEW in roles and public["goal"].count(OLD) == 1)
    return public["goal"].replace(OLD, NEW, 1)

def usage():
    return dict.fromkeys(TOKENS, 0)

def count_tokens(counts, response):
    counts["requests"] += 1
    counts["prompt_tokens"] += len(response["prompt_ids"])
    counts["generated_tokens"] += len(response["generated_ids"])

def warmup(pool, engine, report):
    report["warmup"], report["warmup_checks"] = [], []

    def one(count):
        reply = engine.generate([dict(role="user", content="请只回复 OK")],
                                mode="base", seed=SEED, temperature=count["temperature"], max_new_tokens=3)
        count_tokens(count, reply)
        return tuple(reply["generated_ids"])

    # 原版 Servers 按请求轮询八个 TP1 副本。每组同温同种，跨组不要求相同。
    for temp in (0.0, 0.7):
        samples = [dict(usage(), temperature=temp) for _ in range(CARDS)]
        report["warmup"].extend(samples)
        check = dict(temperature=temp, requests=CARDS, seed=SEED, matched=None)
        report["warmup_checks"].append(check)
        check["matched"] = len(set(pool.map(one, samples))) == 1
        require(check["matched"])

def totals(counts):
    return {k: sum(c[k] for c in counts) for k in TOKENS}


@contextmanager
def quiet():
    # 子进程继承空输出，避免重定向到作业日志时留下回执、路径或认证信息。
    with open(os.devnull, "w") as null:
        saved = [os.dup(fd) for fd in (1, 2)]
        try:
            for fd in (1, 2):
                os.dup2(null.fileno(), fd)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for fd, old in zip((1, 2), saved):
                os.dup2(old, fd)
                os.close(old)
