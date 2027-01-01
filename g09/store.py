"""G09 私有短事务。共享盘只使用 rollback journal，不使用跨机 WAL。"""

import fcntl
import json
import os
import re
import sqlite3
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path


def check(test, message):
    if not test:
        raise ValueError(message)


def pack(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(data):
    return sha256(data).hexdigest()


def mount_check(root, mounts=Path("/proc/self/mountinfo")):
    # Linux mountinfo 的路径可能用八进制转义，选择最长挂载点。
    resolved = root.resolve()
    longest = -1
    options = set()
    for line in mounts.read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields = left.split()
        name = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        if resolved.is_relative_to(name) and len(name) >= longest:
            longest = len(name)
            options = set((fields[5] + "," + right.split()[2]).split(","))
    check(
        longest >= 0
        and options.isdisjoint(
            {
                "localflock",
                "noflock",
                "nolock",
                "nobrl",
                "local_lock=all",
                "local_lock=flock",
                "local_lock=posix",
            }
        ),
        "unsafe file locks",
    )


@contextmanager
def locked(path, *, wait=False):
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            if wait:
                raise
            yield False
        else:
            yield True
    finally:
        os.close(fd)


def publish(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".tmp-", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


def connect(root, *, create=False):
    path = root / "private.sqlite"
    check(not path.is_symlink(), "invalid store")
    mode = "rwc" if create else "rw"
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True)
    try:
        check(
            con.execute("pragma journal_mode").fetchone()[0] == "delete",
            "rollback journal required",
        )
        con.execute("pragma synchronous=FULL")
        return con
    except BaseException:
        con.close()
        raise


def initialize(root, meta, state, plan):
    # 每个阶段一个计划、每个结果一行。只有最新的紧凑历史需要保留在快照中。
    root.mkdir(mode=0o700)
    mount_check(root)
    with locked(root / "db.lock", wait=True):
        con = connect(root, create=True)
        try:
            with con:
                con.execute(
                    "create table control (id integer primary key, data blob, hash text)"
                )
                con.execute("create table plans (seq integer primary key, data blob)")
                con.execute(
                    "create table results (seq integer, i integer, data blob,"
                    " primary key(seq, i)) without rowid"
                )
                con.execute("create table snapshot (id integer primary key, data blob)")
                con.execute("insert into plans values(0,?)", (plan,))
                for index, raw in enumerate((pack(meta), pack(state))):
                    con.execute(
                        "insert into control values(?,?,?)", (index, raw, digest(raw))
                    )
        finally:
            con.close()


def control(con, index):
    data, checksum = con.execute(
        "select data, hash from control where id=?", (index,)
    ).fetchone()
    check(digest(data) == checksum, "control checksum")
    return data


@contextmanager
def session(root):
    # 只在 db.lock 内访问数据库。连接跨轮询保留，事务外不持 SQLite 锁。
    with locked(root / "db.lock", wait=True):
        con = connect(root)
    try:
        yield con
    finally:
        with locked(root / "db.lock", wait=True):
            con.close()


@contextmanager
def transaction(root, con, meta):
    with locked(root / "db.lock", wait=True), con:
        check(control(con, 0) == pack(meta), "batch mismatch")
        old = control(con, 1)
        state = json.loads(old)
        check(state["job"] == meta["job"], "wrong state")
        yield state
        new = pack(state)
        if new != old:
            con.execute(
                "update control set data=?, hash=? where id=1", (new, digest(new))
            )
