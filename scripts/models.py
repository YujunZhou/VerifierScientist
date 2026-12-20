"""Download the two public model revisions only on the staging machine."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PRIMARY = "Qwen/Qwen3.5-4B"
OPTIONAL = "Qwen/Qwen3-8B"


def verify(folder, files):
    for name, (size, identity) in files.items():
        path = folder / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
            raise ValueError(f"Missing, linked, or incomplete model file: {name}")
        with path.open("rb") as stream:
            if identity.startswith("git:"):
                # Small files use the repository's Git blob IDs.
                h = hashlib.sha1(f"blob {size}\0".encode())
                while data := stream.read(1024 * 1024):
                    h.update(data)
                actual = "git:" + h.hexdigest()
            else:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != identity:
            raise ValueError(f"Model file differs from pinned revision: {name}")
    if any(p.name not in files and p.name != ".cache" for p in folder.iterdir()):
        raise ValueError("Use a dedicated folder, unexpected model files present")


def stage(repo, spec, folder, fetch):
    if not re.fullmatch("[0-9a-f]{40}", spec["revision"]):
        raise ValueError("Full revision required")
    files = spec["files"]
    if not files or any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", n) for n in files
    ):
        raise ValueError("Invalid file list")
    if folder.is_symlink() or folder.resolve().is_relative_to(HERE.parent):
        raise ValueError("Store models in dedicated directories outside checkout")
    if fetch:
        from huggingface_hub import snapshot_download

        if folder.exists() and any(
            p.is_symlink() or (p.name not in files and p.name != ".cache")
            for p in folder.iterdir()
        ):
            raise ValueError("Use an empty or previously staged model directory")
        snapshot_download(
            repo_id=repo,
            revision=spec["revision"],
            local_dir=str(folder),
            allow_patterns=list(files),
            token=False,
            max_workers=3,
        )
    verify(folder, files)


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "fetch", "verify"])
    parser.add_argument("--root", type=Path, help="Model store outside the checkout")
    parser.add_argument(
        "--with-worker", action="store_true", help="Also prepare the optional Qwen3-8B"
    )
    args = parser.parse_args(argv)
    if args.action != "plan" and not args.root:
        parser.error("set --root")
    lock = json.loads((HERE / "models.lock.json").read_text())
    for repo in [PRIMARY, OPTIONAL] if args.with_worker else [PRIMARY]:
        spec = lock[repo]
        print(
            repo,
            spec["revision"],
            sum(f[0] for f in spec["files"].values()),
            "bytes",
            flush=True,
        )
        if args.action != "plan":
            folder = args.root.resolve() / repo.split("/")[1]
            stage(repo, spec, folder, args.action == "fetch")
            print("verified", folder, flush=True)


if __name__ == "__main__":
    main()
