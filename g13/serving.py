"""Offline SGLang endpoints. A trained policy never handles a worker request."""

from contextlib import contextmanager
from types import SimpleNamespace
import threading
from vs import model as m
from vs.servers import Servers
from g09.store import check
from g11 import backend


def client(model, spec, pool, role="base"):
    # Both sizes use the pinned base tokenizer including for exported weights.
    # Use the exact G11 decoder (mode=base supports 2048 tokens).
    class Endpoint:
        @staticmethod
        def generate(request_role, payload):
            check(request_role == "base", "role mix")
            return pool.generate(role, payload)

    gen = m.Engine.__new__(m.Engine)
    gen._lock = threading.Lock()
    gen._paths = {"base": str(model)}
    gen._servers = Endpoint()
    gen._family, gen._vocab = spec["family"], spec["vocab"]
    gen.tokenizer = m._tokenizer(model)
    gen._stop = {248044, 248046}
    check(gen._tokenizer_digest() == spec["tokenizer"], "changed tokenizer")
    gen.poll = pool.check
    return gen


def attached(info):
    paths = {"base": info["model"]}
    pool = Servers(paths, {"base": info["fp"]["base"]}, endpoints=info["endpoints"])
    return client(info["model"], info["fp"], pool)


@contextmanager
def pool(size, fp, ids, policy=None):
    f = backend.folder(size)
    paths = {"base": str(f)}
    versions = {"base": fp["base"]}
    groups = {"base": ids}
    if policy:
        paths["policy"] = str(m._directory(policy))
        versions["policy"] = m.model_digest(policy)
        groups = {"base": ids[4:], "policy": ids[:4]}
    server = Servers(paths, versions, groups=groups, seed=11)
    try:
        worker = client(f, fp, server)
        actor = client(f, fp, server, "policy") if policy else worker
        yield SimpleNamespace(
            small=actor, large=actor, actor=actor, worker=worker, endpoint=server.endpoints()
        )
        server.check()
    finally:
        server.close()
