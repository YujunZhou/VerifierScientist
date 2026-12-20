"""Mirror reviewed public context as documents. Never import or check out remote code."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PUBLIC = "https://github.com/YujunZhou/VerifierScientist.git"
FILES = (
    "AGENTS.md",
    "README.md",
    "coordination/STATUS.md",
    "coordination/HANDOFF.md",
    "results/README.md",
    "results/historical_endpoints.csv",
    "results/historical_windows.csv",
    "docs/PROTOCOL.md",
    "docs/SYNC.md",
    "docs/DISPATCH.md",
    "docs/HARNESS.md",
    "docs/MODEL.md",
    "docs/ANALYSIS.md",
    "docs/TRANSFER.md",
    "docs/PREPARATION.md",
)


def git(directory, *args):
    return subprocess.run(
        ["git", *args],
        check=True,
        cwd=directory,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        timeout=90,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def mirror(dest, source=PUBLIC):
    dest = dest.resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Choose a private folder outside the code checkout")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    latest = dest / "CURRENT.md"
    if latest.is_symlink() or (
        latest.exists() and not latest.read_text().startswith("# VerifierScientist · ")
    ):
        raise ValueError("Reserved path already in use")
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp)
        head = (
            git(stage, "ls-remote", "--exit-code", source, "refs/heads/main")
            .decode()
            .split()[0]
        )
        if len(head) != 40 or any(c not in "0123456789abcdef" for c in head):
            raise ValueError("Invalid Git ID")
        destrev = dest / head
        if destrev.exists():
            if destrev.is_symlink() or not (destrev / "SHA256SUMS").is_file():
                raise ValueError("Invalid local snapshot")
            checks = destrev / "SHA256SUMS"
            expected = "".join(
                f"{hashlib.sha256((destrev / f).read_bytes()).hexdigest()}  {f}\n"
                for f in FILES
            )
            if checks.read_text() != expected:
                raise ValueError("Snapshot changed locally")
        else:
            cache = stage / "git"
            git(stage, "init", "--bare", "--quiet", "--template=", str(cache))
            git(cache, "fetch", "--no-tags", "--depth=1", source, "refs/heads/main")
            if git(cache, "rev-parse", "FETCH_HEAD").decode().strip() != head:
                raise RuntimeError("main changed while fetching, retry")
            new = stage / "docs-only"
            checks = []
            for name in FILES:
                obj = head + ":" + name
                if int(git(cache, "cat-file", "-s", obj)) > 512000:
                    raise ValueError("Document too large")
                data = git(cache, "cat-file", "blob", obj)
                text = data.decode("utf-8")
                if name.endswith(".md"):
                    for prefix in ("vs/", "tests/", "scripts/"):
                        text = text.replace(
                            "](../" + prefix,
                            f"](https://github.com/YujunZhou/VerifierScientist/blob/{head}/"
                            + prefix,
                        )
                    data = text.encode()
                path = new / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                checks.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            (new / "SHA256SUMS").write_text("".join(checks))
            new.rename(destrev)
        marker = stage / "current"
        marker.write_text(
            f"# VerifierScientist · {head}\n\n"
            f"[当前状态]({head}/coordination/STATUS.md) · [Agent 交接]({head}/coordination/HANDOFF.md) · "
            f"[历史结果]({head}/results/README.md) · [运行说明]({head}/README.md)\n\n"
            "这是文档快照。正在运行的批次沿用初始化时的代码与协议。\n"
        )
        os.replace(marker, latest)
    return head


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--watch", type=int, metavar="SECONDS")
    parser.add_argument(
        "--ssh", action="store_true", help="Use the same public repository over Git SSH"
    )
    args = parser.parse_args(argv)
    if args.watch is not None and args.watch < 60:
        parser.error("use at least 60 seconds")
    previous = None
    while True:
        try:
            rev = mirror(
                args.dest,
                "git@github.com:YujunZhou/VerifierScientist.git"
                if args.ssh
                else PUBLIC,
            )
            if rev != previous:
                print("context", rev, flush=True)
            previous = rev
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
            print("文档同步失败，保留上一版", type(err).__name__, file=sys.stderr)
            if not args.watch:
                return 1
        if not args.watch:
            return 0
        time.sleep(args.watch)


if __name__ == "__main__":
    raise SystemExit(main())
