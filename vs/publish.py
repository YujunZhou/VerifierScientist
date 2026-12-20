"""Optional relay for aggregated reports. No network activity on import or in workers."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time

from .dispatch import Queue, _atomic, _lock
from .report import ALLOWED, render


_STATUSES = {"pending", "running", "done", "skipped", "failed"}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}")
_SENSITIVE = re.compile(
    r"password|passwd|credential|secret|api[_.-]?key|authorization|private[_.-]?key|"
    r"github_pat_|gh[pousr]_|(?:^|[_.-])(?:sk-|hf_)|(?:^|[_.-])(?:token|prompt|labels?|trace|raw|hostname)(?:$|[_.-])",
    re.I,
)
_RESULTS = "refs/heads/results"
_CONTROL = "refs/heads/control"


def _require(ok):
    if not ok:
        raise ValueError("不符合发布或控制约定")


def _destination(remote, confirm_private=False):
    # Never look up remotes in a source checkout or in global Git config.
    if not re.fullmatch(
        r"git@github\.com:[A-Za-z0-9_-]+/[A-Za-z0-9_][A-Za-z0-9._-]*", remote
    ):
        _require(remote.startswith("/") and ":" not in remote and remote.isprintable())
    else:
        _require(confirm_private)
        _require(
            remote.lower().removesuffix(".git")
            != "git@github.com:yujunzhou/verifierscientist"
        )
    return remote


def _safe_name(name):
    return (
        isinstance(name, str) and _NAME.fullmatch(name) and not _SENSITIVE.search(name)
    )


def _json(data):
    def unique(pairs):
        d = dict(pairs)
        _require(len(d) == len(pairs))
        return d

    obj = json.loads(data.decode("utf8"), object_pairs_hook=unique)
    _require(
        isinstance(obj, dict)
        and type(obj.get("version")) is int
        and obj["version"] == 1
    )
    return obj


def _summary(data):
    s = _json(data)
    _require(s.keys() == {"version", "demo", "batch", "counts", "rows"})
    _require(
        type(s["demo"]) is bool
        and isinstance(s["batch"], str)
        and re.fullmatch("[0-9a-f]{12}", s["batch"])
    )
    _require(
        isinstance(s["counts"], dict)
        and s["counts"].keys() <= _STATUSES
        and all(type(n) is int and n >= 0 for n in s["counts"].values())
    )
    _require(isinstance(s["rows"], dict))
    metrics = ALLOWED | {"sealed", "selected"}
    prefixes = {"", "train", "eval", "complete_inputs"} | {
        "probe." + k
        for k in (
            "boundary",
            "delivery",
            "both",
            "original",
            "template",
            "length",
            "excerpt",
        )
    }
    for name, row in s["rows"].items():
        _require(
            _safe_name(name)
            and isinstance(row, dict)
            and row.get("status") in _STATUSES
        )
        if "sealed" in row:
            _require(row["sealed"] == 1 and set(row) == {"sealed", "status"})
        for k, x in row.items():
            if k != "status":
                prefix, _, metric = k.rpartition(".")
                _require(
                    not k.startswith(".") and prefix in prefixes and metric in metrics
                )
                _require(x is None or type(x) in (int, float) and math.isfinite(x))
    _require(Counter(s["counts"]) == Counter(r["status"] for r in s["rows"].values()))
    return s


def _read(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        data = stream.read(16 * 1024 * 1024 + 1)
        _require(len(data) == info.st_size <= 16 * 1024 * 1024)
        return data


def _snapshot(root):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with _lock(root / ".outbox.lock"):
        folder = os.open(root / "outbox", flags)
        try:
            names = set(os.listdir(folder))
            _require(
                {"INDEX.md", "DECISIONS.md", "summary.json"} == names - {"reports"}
            )
            files = {k: _read(folder, k) for k in names - {"reports"}}
            if "reports" in names:
                reports = os.open("reports", flags, dir_fd=folder)
                try:
                    for name in os.listdir(reports):
                        _require(name.endswith(".md") and _safe_name(name[:-3]))
                        files["reports/" + name] = _read(reports, name)
                finally:
                    os.close(reports)
        finally:
            os.close(folder)
    summary = _summary(files.pop("summary.json"))
    # Render again from validated fields. Reject additions even inside allowed files.
    expected = {name: text.encode("utf8") for name, text in render(summary).items()}
    _require(files == expected)
    files["summary.json"] = (
        json.dumps(summary, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    return files, summary


def _outside_tree(path):
    for parent in path.parents:
        # A shared sticky mount (e.g. /tmp) is not a trusted project boundary.
        if parent.stat().st_mode & stat.S_ISVTX:
            break
        _require(not (parent / ".git").exists())


class Relay:
    def __init__(self, root, remote, checkout, confirm_private=False):
        self.remote = _destination(remote, confirm_private)
        self.root = root.resolve(strict=True)
        self.checkout = checkout.absolute()
        _require(not root.is_symlink() and self.checkout == checkout.resolve())
        _require(self.root not in self.checkout.parents and self.root != self.checkout)
        _outside_tree(self.checkout)
        if remote.startswith("/"):
            destination = Path(remote).resolve()
            _require(
                destination == Path(remote) and not (destination / ".git").exists()
            )
            _outside_tree(destination)
            _require(
                self.root != destination
                and self.root not in destination.parents
                and destination not in self.checkout.parents
                and self.checkout not in destination.parents
                and destination != self.checkout
            )
        binding = json.dumps([str(self.root), remote]).encode()
        marker = self.checkout / "binding"
        self.repo = self.checkout / "objects.git"
        if self.checkout.exists():
            st = self.checkout.stat()
            _require(st.st_uid == os.getuid() and not st.st_mode & 0o077)
            _require(
                marker.is_file()
                and not marker.is_symlink()
                and marker.read_bytes() == binding
            )
            _require(self.repo.is_dir() and not self.repo.is_symlink())
        else:
            self.checkout.mkdir(mode=0o700)
            self.git(
                "init",
                "--bare",
                "--template=",
                "--initial-branch=results",
                str(self.repo),
            )
            _atomic(marker, binding)

    def git(self, *args):
        env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "SSH_AUTH_SOCK")
            if k in os.environ
        }
        env.update(
            GIT_ALLOW_PROTOCOL="file:ssh",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_TERMINAL_PROMPT="0",
            GIT_SSH_COMMAND="ssh -oBatchMode=yes -oStrictHostKeyChecking=yes -oConnectTimeout=10",
            GIT_AUTHOR_NAME="Report relay",
            GIT_COMMITTER_NAME="Report relay",
            GIT_AUTHOR_EMAIL="relay@example.invalid",
            GIT_COMMITTER_EMAIL="relay@example.invalid",
        )
        cmd = ["git", "-c", "core.hooksPath=" + os.devnull, "-c", "gc.auto=0"]
        if args[0] != "init":
            cmd.append("--git-dir=" + str(self.repo))
        return subprocess.run(
            cmd + list(args),
            cwd=self.checkout,
            env=env,
            input=b"",
            capture_output=True,
            check=True,
            timeout=90,
        ).stdout

    def record(self):
        files, summary = _snapshot(self.root)
        prev = (
            self.git("for-each-ref", "--format=%(objectname)", _RESULTS)
            .decode()
            .strip()
        )
        if prev:
            old = _summary(self.git("show", prev + ":results/summary.json"))
            _require((old["batch"], old["demo"]) == (summary["batch"], summary["demo"]))
            _require(old["rows"].keys() <= summary["rows"].keys())
            for name, row in old["rows"].items():
                if row["status"] in ("done", "failed", "skipped") and not row.get(
                    "sealed"
                ):
                    _require(summary["rows"][name] == row)
            decisions = self.git("show", prev + ":results/DECISIONS.md")
            _require(
                set(decisions.splitlines()) <= set(files["DECISIONS.md"].splitlines())
            )
        # Use only a fresh temporary tree. No Git command sees the worker directory.
        with tempfile.TemporaryDirectory(dir=self.checkout) as temp:
            folder = Path(temp) / "results"
            (folder / "reports").mkdir(parents=True)
            for name, content in files.items():
                (folder / name).write_bytes(content)
            self.git("--work-tree=" + temp, "add", "--all", "--", ":/")
            tree = self.git("write-tree").decode().strip()
        if prev:
            _require(
                not self.git(
                    "diff-tree",
                    "-r",
                    "--no-renames",
                    "--name-only",
                    "--diff-filter=MDT",
                    prev,
                    tree,
                    "--",
                    "results/reports",
                )
            )
            if tree == self.git("rev-parse", prev + "^{tree}").decode().strip():
                return summary
        parents = ["-p", prev] if prev else []
        head = (
            self.git("commit-tree", tree, *parents, "-m", "汇总 " + summary["batch"])
            .decode()
            .strip()
        )
        self.git("update-ref", _RESULTS, head, prev)
        return summary

    def control(self, batch, tip):
        self.git("fetch", "--no-tags", "--no-recurse-submodules", self.remote, _CONTROL)
        _require(self.git("rev-parse", "FETCH_HEAD").decode().strip() == tip)
        tree = self.git("ls-tree", "-z", tip)
        _require(re.fullmatch(rb"100644 blob [0-9a-f]+\tcontrol\.json\x00", tree))
        obj = tip + ":control.json"
        _require(int(self.git("cat-file", "-s", obj)) <= 4096)
        command = _json(self.git("cat-file", "blob", obj))
        seq, action = command["seq"], command["action"]
        fields = {
            "pause": set(),
            "resume": set(),
            "cancel": {"name"},
            "reorder": {"name", "priority"},
        }
        _require(
            set(command)
            == {"version", "batch", "seq", "action", "expires"} | fields[action]
        )
        _require(command["batch"] == batch and type(seq) is int and 0 < seq < 2**63)
        _require(type(command["expires"]) is int)
        if "name" in command:
            _require(_safe_name(command["name"]))
        if "priority" in command:
            _require(
                type(command["priority"]) is int and abs(command["priority"]) <= 10**6
            )
        meta = self.root / ".dispatch"
        _require((meta / "state.json").is_file())
        q = Queue(self.root)
        cursor = meta / ("control-" + batch)
        _require(not cursor.exists() or seq > int(cursor.read_text()))
        # Consume before dispatch. After a crash require a higher sequence, never replay.
        _atomic(cursor, str(seq).encode())
        _require(time.time() < command["expires"])
        if action == "pause":
            q.pause()
        elif action == "resume":
            q.resume()
        elif action == "cancel":
            q.cancel(command["name"])
        else:
            q.reorder(command["name"], command["priority"])
        print("已执行控制", seq, action, flush=True)

    def sync(self, batch):
        refs = [_RESULTS, _CONTROL] if batch else [_RESULTS]
        tips = {
            ref: oid
            for oid, ref in (
                line.split()
                for line in self.git("ls-remote", "--heads", self.remote, *refs)
                .decode()
                .splitlines()
            )
        }
        if batch and _CONTROL in tips:
            try:
                self.control(batch, tips[_CONTROL])
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RecursionError,
                subprocess.SubprocessError,
            ):
                print("忽略控制，检查序号、权限、格式、时效或任务状态", file=sys.stderr)
        last = self.checkout / "published"
        remote = tips.get(_RESULTS)
        head = self.git("rev-parse", _RESULTS).decode().strip()
        if remote != head:
            if remote:
                self.git("merge-base", "--is-ancestor", remote, head)
            if last.exists():
                _require(remote is not None)
                self.git("merge-base", "--is-ancestor", last.read_text(), remote)
            self.git("push", "--no-follow-tags", self.remote, head + ":" + _RESULTS)
        if not last.exists() or last.read_text() != head:
            _atomic(last, head.encode())
        print("结果已同步", head[:12], flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="仅同步至已授权、独立、非公开的结果仓库")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--remote", required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument(
        "--confirm-private",
        action="store_true",
        help="已核实 SSH 目标为单独的私有结果仓库",
    )
    p.add_argument("--control-batch", help="明确授权受保护 control 分支控制指定批次")
    p.add_argument("--once", action="store_true")
    p.add_argument("--interval", type=int, default=60)
    args = p.parse_args(argv)
    if args.interval < 1:
        p.error("轮询间隔须为正数")
    try:
        _destination(args.remote, args.confirm_private)
    except ValueError:
        print("拒绝目标，请指定独立私有结果仓库并确认权限", file=sys.stderr)
        return 1
    retry_at, failures = 0, 0
    while True:
        try:
            with _lock(args.root / ".publish.lock"):
                relay = Relay(
                    args.root, args.remote, args.checkout, args.confirm_private
                )
                summary = relay.record()
                if time.monotonic() >= retry_at:
                    try:
                        _require(
                            args.control_batch is None
                            or args.control_batch == summary["batch"]
                        )
                        relay.sync(args.control_batch)
                    except (ValueError, OSError, subprocess.SubprocessError):
                        delay = (300, 900, 3600)[min(failures, 2)]
                        failures += 1
                        retry_at = time.monotonic() + delay
                        raise
                    failures = 0
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
            RecursionError,
            subprocess.SubprocessError,
        ) as exc:
            print("同步未完成，保留本地快照", type(exc).__name__, file=sys.stderr)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
