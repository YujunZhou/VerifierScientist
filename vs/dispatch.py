"""整组 GPU 共享的离线任务队列。部署和文件系统要求见 docs/DISPATCH.md。"""

import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid


REFERENCE_GPU_HOURS = 2000


class FatalError(RuntimeError):
    """该逻辑任务不能按原配置安全重试。"""


class _BudgetExhausted(FatalError):
    """运行中的预算已耗尽。保留本轮记录，跳过后续相关任务。"""


class Paused(Exception):
    """Yield the current segment; only accepted parent snapshots may be restored."""


def _encode(value, *, canonical=False):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=canonical,
        separators=(",", ":"),
    ).encode()


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
            _sync_dir(path.parent)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


@contextmanager
def _lock(path, *, blocking=True, create=True):
    """锁文件不替换。进程退出由内核释放，避免用超时直接删除互斥锁。"""
    with path.open("a+b" if create else "r+b") as stream:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(stream, flags)
        except BlockingIOError:
            if blocking:
                raise
            yield False
        else:
            yield True


def _manifest(directory, *, sync=False):
    """只收录本轮独立产物。拒绝符号链接、硬链接和特殊文件。"""
    out = {}

    def scan(folder):
        if folder.is_symlink() or not folder.is_dir():
            raise FatalError("invalid artifact directory")
        for child in folder.iterdir():
            if child.is_symlink():
                raise FatalError("symlink in artifacts")
            if child.is_dir():
                scan(child)
            elif child.is_file() and child.stat().st_nlink == 1:
                digest = hashlib.sha256()
                with child.open("rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(block)
                    if sync:
                        os.fsync(f.fileno())
                out[str(child.relative_to(directory))] = digest.hexdigest()
            else:
                raise FatalError("non-private artifact")
        if sync:
            _sync_dir(folder)

    scan(directory)
    return out


def _name(value):
    if (
        not isinstance(value, str)
        or value in ("", ".", "..")
        or not value.isprintable()
        or "/" in value
        or "\\" in value
    ):
        raise ValueError("invalid task name")
    return value


def _number(value, *, zero=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (not zero and value == 0)
    ):
        raise ValueError(
            "expected a finite positive number"
            if not zero
            else "expected a nonnegative finite number"
        )
    return value


def validate_group(gpus_per_job, actor_gpus):
    if (
        type(gpus_per_job) is not int
        or type(actor_gpus) is not int
        or not 2 <= actor_gpus < gpus_per_job
        or 192 % actor_gpus
    ):
        raise ValueError(
            "ACTOR_GPUS must be >=2, divide 192 and leave at least one "
            "GPU in GPUS_PER_JOB for frozen inference"
        )


def _skip_dependents(jobs):
    # 允许先登记子项，缺少依赖时保留 pending。
    changed = True
    while changed:
        changed = False
        for job in jobs.values():
            if job["state"] == "pending" and any(
                jobs.get(dep, {}).get("state") in ("failed", "skipped")
                for dep in job["deps"]
            ):
                job.update(state="skipped", reason="dependency")
                changed = True


def _active(jobs):
    for name, job in jobs.items():
        if job["state"] == "running":
            yield name, job["attempts"][-1]


def _usage(state, now):
    """Cumulative GPU seconds, including every currently held attempt."""
    return state["spent"] + sum(
        a["gpus"] * max(0, now - a["start"]) for _, a in _active(state["jobs"])
    )


def _remaining(state, now, reserve=False):
    """Wall seconds for admission of one group or for all active groups."""
    limits = state["limits"]
    # Standalone synthetic budget tests may use one abstract accounting unit.
    width = limits.get("gpus_per_job", 1)
    gpu = limits.get("gpu_hours", math.inf) * 3600 - _usage(state, now)
    if reserve:
        for name, a in _active(state["jobs"]):
            estimate = state["jobs"][name]["payload"].get("estimate_seconds", 0)
            gpu -= a["gpus"] * max(0, estimate - max(0, now - a["start"]))
    else:
        width = sum(a["gpus"] for _, a in _active(state["jobs"])) or width
    return max(0, min(gpu / width, limits.get("deadline", math.inf) - now))


def _settle(state, job, now, *, digest=None, error=None, fatal=False):
    attempt = job["attempts"][-1]
    attempt["end"] = now
    state["spent"] += attempt["gpus"] * max(0, now - attempt["start"])
    if digest is not None:
        attempt["digest"] = digest
        job["state"] = "done"
    else:
        attempt["error"] = error
        if error == "budget":
            job.update(state="skipped", reason="budget")
        elif error == "paused":
            job["state"] = "pending"
        else:
            attempts = sum(a.get("error") != "paused" for a in job["attempts"])
            job["state"] = "failed" if fatal or attempts >= 3 else "pending"
        _skip_dependents(state["jobs"])


class Queue:
    """一个 root 对应一个已批准批次。名称和 payload 作为不可改写的登记信息。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._meta = self.root / ".dispatch"
        self._attempts = self.root / "attempts"
        self._meta.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._attempts.mkdir(exist_ok=True, mode=0o700)
        self._state = self._meta / "state.json"
        self._mutex = self._meta / "queue.lock"
        self._scan = self._meta / "scan.lock"
        self._cache = (None, None)
        if not self._state.exists():
            with _lock(self._mutex):
                if not self._state.exists():
                    self._save(
                        {
                            "format": 2,
                            "jobs": {},
                            "limits": {},
                            "spent": 0.0,
                            "paused": False,
                            "controls": [],
                        }
                    )

    def _read(self, *, edit=False):
        # 每次修改都持锁后重新打开。只读调用可复用同一原子快照。
        with self._state.open("rb") as stream:
            st = os.fstat(stream.fileno())
            key = (st.st_ino, st.st_mtime_ns, st.st_size)
            cached, snapshot = self._cache
            if not edit and key == cached:
                return snapshot
            state = json.load(stream)
        if state["format"] != 2:
            raise RuntimeError("unsupported queue format, use the original checkout")
        if not edit:
            self._cache = (key, state)
        return state

    def _save(self, state):
        _atomic(self._state, _encode(state))

    def add(self, name, payload, *, deps=(), priority=100):
        _name(name)
        if (
            not isinstance(payload, dict)
            or type(priority) is not int
            or isinstance(deps, str)
        ):
            raise ValueError(
                "expected a dict payload, integer priority and a list of dependencies"
            )
        if "estimate_seconds" in payload:
            _number(payload["estimate_seconds"])
        deps = sorted(set(_name(d) for d in deps))
        spec = json.loads(_encode(payload))

        def exists(jobs):
            if name not in jobs:
                return False
            job = jobs[name]
            if (
                job["deps"] != deps
                or job["original_priority"] != priority
                or _encode(job["payload"], canonical=True)
                != _encode(spec, canonical=True)
            ):
                raise ValueError("task definition changed: " + name)
            return True

        if exists(self._read()["jobs"]):
            return
        with _lock(self._mutex):
            state = self._read(edit=True)
            jobs = state["jobs"]
            if exists(jobs):
                return
            todo, seen = list(deps), set()
            while todo:
                dep = todo.pop()
                if dep == name:
                    raise ValueError("cyclic dependencies")
                if dep in jobs and dep not in seen:
                    seen.add(dep)
                    todo.extend(jobs[dep]["deps"])
            jobs[name] = dict(
                payload=spec,
                deps=deps,
                state="pending",
                attempts=[],
                priority=priority,
                original_priority=priority,
            )
            _skip_dependents(jobs)
            self._save(state)

    def add_many(self, entries):
        """Commit a wave of newly ready jobs in a single locked snapshot."""
        with _lock(self._mutex):
            state = self._read(edit=True)
            jobs = state["jobs"]
            for name, payload, deps, priority in entries:
                _name(name)
                if (
                    name in jobs
                    or not isinstance(payload, dict)
                    or type(priority) is not int
                    or isinstance(deps, str)
                ):
                    raise ValueError("invalid or duplicate job")
                deps = sorted(set(_name(k) for k in deps))
                if any(jobs.get(k, {}).get("state") != "done" for k in deps):
                    raise ValueError("wave includes unfinished dependency")
                if "estimate_seconds" in payload:
                    _number(payload["estimate_seconds"])
                jobs[name] = dict(
                    payload=payload,
                    deps=deps,
                    state="pending",
                    attempts=[],
                    priority=priority,
                    original_priority=priority,
                )
            self._save(state)

    def receipt(self, name):
        """Cache immutable scalar summaries only for planning and local reporting.

        Workers still read and verify all consumed artifacts via artifacts().
        """
        job = self._read()["jobs"][name]
        if job["state"] != "done":
            raise RuntimeError("missing job")
        attempt = job["attempts"][-1]
        key = (name, attempt["digest"])
        if not hasattr(self, "_receipts"):
            self._receipts = {}
        if key not in self._receipts:
            self._receipts[key] = self.result(name)
        return self._receipts[key]

    def status(self):
        return {name: job["state"] for name, job in self._read()["jobs"].items()}

    def payload(self, name):
        return json.loads(_encode(self._read()["jobs"][name]["payload"]))

    def _winner(self, name):
        job = self._read()["jobs"][name]
        if job["state"] != "done":
            raise RuntimeError("job has no accepted result")
        attempt = job["attempts"][-1]
        folder = self._attempts / attempt["id"]
        try:
            data = (folder / "result.json").read_bytes()
        except OSError as exc:
            raise FatalError("unreadable result") from exc
        if hashlib.sha256(data).hexdigest() != attempt["digest"]:
            raise FatalError("result checksum mismatch")
        return folder / "work", json.loads(data)

    def result(self, name):
        return self._winner(name)[1]["summary"]

    def document(self, name, filename):
        """Verify a single top-level JSON file independently of any model shards."""
        if Path(filename).name != filename or not filename.endswith(".json"):
            raise FatalError("invalid document")
        directory, report = self._winner(name)
        src = directory / filename
        if (
            directory.is_symlink()
            or src.is_symlink()
            or not src.is_file()
            or src.stat().st_nlink != 1
        ):
            raise FatalError("invalid document source")
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != report["files"].get(filename):
            raise FatalError("document checksum mismatch")
        return json.loads(data)

    def artifacts(self, name):
        directory, report = self._winner(name)
        if _manifest(directory) != report["files"]:
            raise FatalError("artifact checksum mismatch")
        return directory

    def checkpoint(self):
        state = self._read()
        if state["paused"]:
            raise Paused("operator pause")
        self.check_budget()

    def budget_seconds(self):
        return _remaining(self._read(), time.time())

    def check_budget(self):
        if self.budget_seconds() <= 0:
            raise _BudgetExhausted("queue budget exhausted")

    @contextmanager
    def group_clock(self, width):
        """Account for the lifetime of one GPU group, including queue waits.

        Keep this advisory meter independent of task admission. A process
        that dies leaves a last heartbeat, never a permanently running timer.
        """
        directory = self._meta / "groups"
        directory.mkdir(exist_ok=True, mode=0o700)
        ticket = directory / (uuid.uuid4().hex + ".json")
        pulse = ticket.with_suffix(".lock")
        with _lock(pulse):
            start = time.time()
            record = dict(start=start, width=width)
            _atomic(ticket, _encode(record))
            stop = threading.Event()

            def beat():
                while not stop.wait(60):
                    os.utime(pulse)

            thread = threading.Thread(target=beat, daemon=True)
            thread.start()
            try:
                yield
            finally:
                stop.set()
                thread.join()
                _atomic(ticket, _encode(dict(record, end=time.time())))

    def _group_usage(self, now):
        seconds = lost = live = 0
        for ticket in (self._meta / "groups").glob("*.json"):
            session = json.loads(ticket.read_bytes())
            end = session.get("end")
            if end is None:
                pulse = ticket.with_suffix(".lock")
                with _lock(pulse, blocking=False, create=False) as available:
                    if available:
                        end = json.loads(ticket.read_bytes()).get("end")
                        if end is None:
                            lost += 1
                            end = min(now, pulse.stat().st_mtime)
                    else:
                        live += 1
                        end = now
            seconds += session["width"] * max(0, end - session["start"])
        return seconds / 3600, lost, live

    def info(self):
        state = self._read()
        now = time.time()
        jobs = {
            name: {k: v for k, v in job.items() if k != "payload"}
            for name, job in state["jobs"].items()
        }
        active = list(_active(jobs))
        remaining = _remaining(state, now)
        group_hours, lost, live = self._group_usage(now)
        hours = max(group_hours, _usage(state, now) / 3600)
        report = dict(
            group_gpu_hours=group_hours,
            registered_groups=live,
            interrupted_groups=lost,
            reference_gpu_hours=REFERENCE_GPU_HOURS,
            budget_notice="over"
            if hours >= REFERENCE_GPU_HOURS
            else "near"
            if hours >= 0.9 * REFERENCE_GPU_HOURS
            else "normal",
            paused=state["paused"],
            limits=state["limits"],
            active_jobs=len(active),
            active_gpus=sum(a["gpus"] for _, a in active),
            gpu_hours=_usage(state, now) / 3600,
            budget_seconds=remaining if math.isfinite(remaining) else None,
            jobs=jobs,
            controls=state["controls"],
            stale=[n for n, a in active if self._stale(a, now)],
        )
        return json.loads(_encode(report))

    def _control(self, action, **params):
        with _lock(self._mutex):
            state = self._read(edit=True)
            if action in ("pause", "resume"):
                state["paused"] = action == "pause"
            elif action == "limit":
                limits = state["limits"]
                if "gpus_per_job" in params and (
                    "gpus_per_job" in limits or state["jobs"]
                ):
                    raise ValueError("campaign GPU allocation is immutable")
                if params.get("max_workers", math.inf) < sum(
                    1 for _ in _active(state["jobs"])
                ):
                    raise ValueError("max_jobs below active groups, pause first")
                for k, v in params.items():
                    if v > limits.get(k, math.inf):
                        field = "max_jobs" if k == "max_workers" else k
                        raise ValueError("cannot increase " + field)
                limits.update(params)
            else:
                job = state["jobs"][params["name"]]
                if job["state"] != "pending":
                    raise ValueError("only pending tasks may be changed")
                if action == "cancel":
                    job.update(state="skipped", reason="cancel")
                    _skip_dependents(state["jobs"])
                else:
                    job["priority"] = params["priority"]
            log = state["controls"]
            log.append(
                dict(seq=len(log) + 1, time=time.time(), action=action, **params)
            )
            self._save(state)

    def pause(self):
        self._control("pause")

    def resume(self):
        self._control("resume")

    def cancel(self, name):
        self._control("cancel", name=name)

    def reorder(self, name, priority):
        if type(priority) is not int:
            raise ValueError("priority must be an integer")
        self._control("reorder", name=name, priority=priority)

    def limit(
        self,
        *,
        max_workers=None,
        gpu_hours=None,
        deadline=None,
        gpus_per_job=None,
        actor_gpus=None,
    ):
        if max_workers is not None and type(max_workers) is not int:
            raise ValueError("max_jobs must be an integer")
        if gpus_per_job is not None or actor_gpus is not None:
            validate_group(gpus_per_job, actor_gpus)
        limits = {
            k: _number(v)
            for k, v in dict(
                max_workers=max_workers,
                gpu_hours=gpu_hours,
                deadline=deadline,
                gpus_per_job=gpus_per_job,
                actor_gpus=actor_gpus,
            ).items()
            if v is not None
        }
        if not limits:
            raise ValueError("no limit specified")
        self._control("limit", **limits)

    def _stale(self, attempt, now):
        pulse = self._attempts / attempt["id"] / "owner.lock"
        return now - pulse.stat().st_mtime >= attempt["lease"]

    def _recover(self, state, now):
        fresh, changed = False, False
        for name, attempt in _active(state["jobs"]):
            if not self._stale(attempt, now):
                fresh = True
                continue
            # 心跳仅用于发现失联。不能取得持有锁时，不得发放第二份。
            path = self._attempts / attempt["id"] / "owner.lock"
            with _lock(path, blocking=False, create=False) as released:
                if released:
                    _settle(state, state["jobs"][name], now, error="lost_owner")
                    changed = True
        if changed:
            self._save(state)
        return fresh

    def _claim(self, stack, lease):
        with _lock(self._mutex):
            state = self._read(edit=True)
            now = time.time()
            live = self._recover(state, now)
            jobs = state["jobs"]
            remaining = _remaining(state, now, reserve=True)
            if state["paused"] or _remaining(state, now) <= 0:
                return None, False
            if sum(1 for _ in _active(jobs)) >= state["limits"].get(
                "max_workers", math.inf
            ):
                return None, live
            candidates = (
                n
                for n, j in jobs.items()
                if j["state"] == "pending"
                and remaining > 0
                and j["payload"].get("estimate_seconds", 0) <= remaining
                and all(jobs.get(d, {}).get("state") == "done" for d in j["deps"])
            )
            name = min(candidates, key=lambda n: jobs[n]["priority"], default=None)
            if name is None:
                return None, live
            token = uuid.uuid4().hex
            folder = self._attempts / token
            folder.mkdir(mode=0o700)
            (folder / "work").mkdir(mode=0o700)
            stack.enter_context(_lock(folder / "owner.lock"))
            _sync_dir(folder)
            _sync_dir(self._attempts)
            job = jobs[name]
            limits = state["limits"]
            gpus = limits.get("gpus_per_job", int("gpu_hours" in limits))
            job["attempts"].append(dict(id=token, start=now, lease=lease, gpus=gpus))
            job["state"] = "running"
            self._save(state)
            return (name, job["payload"], token), True

    def _execute(self, handler, claim, interval):
        name, payload, token = claim
        folder = self._attempts / token
        work = folder / "work"
        stop = threading.Event()

        def heartbeat():
            while not stop.wait(interval):
                os.utime(folder / "owner.lock")

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            try:
                self.check_budget()
                summary = handler(name, payload, work)
                if not isinstance(summary, dict):
                    raise FatalError("handler must return a dict")
                files = _manifest(work, sync=True)
                try:
                    data = _encode(dict(summary=summary, files=files))
                except (ValueError, TypeError) as exc:
                    raise FatalError("handler returned invalid JSON") from exc
                _atomic(folder / "result.json", data)
                outcome = dict(digest=hashlib.sha256(data).hexdigest())
            except _BudgetExhausted:
                outcome = dict(error="budget")
            except Paused:
                outcome = dict(error="paused")
            except Exception as exc:
                # 未知的显存故障不能自动改批量；由上层显式实现等效处理。
                fatal = (
                    isinstance(exc, (FatalError, MemoryError))
                    or type(exc).__name__ == "OutOfMemoryError"
                )
                outcome = dict(error=type(exc).__name__, fatal=fatal)
            with _lock(self._mutex):
                state = self._read(edit=True)
                job = state["jobs"][name]
                if job["state"] != "running" or job["attempts"][-1]["id"] != token:
                    raise RuntimeError("expired attempt cannot publish")
                now = time.time()
                if "digest" in outcome and _remaining(state, now) <= 0:
                    outcome = dict(error="budget")
                _settle(state, job, now, **outcome)
                self._save(state)
        finally:
            stop.set()
            thread.join()

    def run(
        self,
        handler,
        *,
        once=False,
        tick=None,
        poll_seconds=2,
        idle_seconds=0,
        exit_when_complete=False,
        heartbeat_seconds=60,
        lease_seconds=600,
    ):
        """每轮先执行 tick，再尝试领取一项。返回本进程执行的尝试数。"""
        _number(poll_seconds)
        _number(idle_seconds, zero=True)
        if _number(heartbeat_seconds) >= _number(lease_seconds):
            raise ValueError("heartbeat must be shorter than lease")
        count, idle = 0, None
        while True:
            with ExitStack() as stack:
                with _lock(self._scan):
                    if tick is not None:
                        tick()
                    claim, live = self._claim(stack, lease_seconds)
                if claim:
                    self._execute(handler, claim, heartbeat_seconds)
                    count += 1
            if once:
                return count
            if claim or live:
                idle = None
            else:
                if exit_when_complete and not any(
                    s in ("running", "pending") for s in self.status().values()
                ):
                    return count
                if idle is None:
                    idle = time.monotonic()
                left = idle_seconds - (time.monotonic() - idle)
                if left <= 0:
                    return count
            if not claim:
                budget = self.budget_seconds()
                if budget <= 0:
                    return count
                wait = poll_seconds if live else min(poll_seconds, left)
                time.sleep(min(budget, wait))


def main():
    parser = argparse.ArgumentParser(description="本地共享任务队列控制")
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("status", "pause", "resume"):
        commands.add_parser(action)
    commands.add_parser("cancel").add_argument("name")
    reorder = commands.add_parser("reorder")
    reorder.add_argument("name")
    reorder.add_argument("priority", type=int)
    limit = commands.add_parser("limit")
    limit.add_argument("--max-jobs", type=int, dest="max_workers")
    limit.add_argument("--gpu-hours", type=float)
    limit.add_argument("--deadline", type=float, help="Unix UTC 秒")
    args = vars(parser.parse_args())
    root, action = args.pop("root"), args.pop("action")
    if not (root / ".dispatch" / "state.json").exists():
        parser.error("没有此队列")
    q = Queue(root)
    try:
        if action != "status":
            getattr(q, action)(**args)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(q.info(), ensure_ascii=False))


if __name__ == "__main__":
    main()
