"""Verify and install one local archive. No downloading or target evaluation."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import tarfile
import tempfile


BUNDLES = Path(__file__).resolve().parents[1] / "bundles"


def checksum(transfer, kind):
    """Read the commitment without opening any archive."""
    if kind not in ("sources", "holdout"):
        raise ValueError("Unknown input type")
    name = kind + ".tar.gz"
    lines = (transfer / "SHA256SUMS").read_text().splitlines()
    hashes = [
        line.split()[0]
        for line in lines
        if re.fullmatch(r"[0-9a-f]{64}  " + re.escape(name), line)
    ]
    if len(hashes) != 1:
        raise ValueError("Checksum mismatch")
    return hashes[0]


def install(transfer, dest, kind, *, expected=None):
    if kind not in ("sources", "holdout"):
        raise ValueError("Unknown input type")
    name = kind + ".tar.gz"
    dest = dest.resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use private storage outside the checkout")
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = dest / kind
    if target.exists() or target.is_symlink():
        raise FileExistsError("Never overwrite an existing input")
    declared = checksum(transfer, kind)
    if expected is not None and declared != expected:
        raise ValueError("Checksum mismatch against frozen campaign")
    src = transfer / name
    if src.is_symlink() or not src.is_file() or src.stat().st_size > 64000000:
        raise ValueError("Invalid archive")
    with src.open("rb") as stream, tempfile.TemporaryDirectory(dir=dest) as tmp:
        if declared != hashlib.file_digest(stream, "sha256").hexdigest():
            raise ValueError("Checksum mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as archive:
            total = 0
            for i, m in enumerate(archive):
                total += m.size
                parts = m.name.rstrip("/").split("/")
                if (
                    not (m.isdir() or m.isreg())
                    or not all(p not in ("", ".", "..") for p in parts)
                    or parts[0] != kind
                    or (len(parts) > 1 and parts[1] not in ("finance", "daily_life"))
                    or i >= 2500
                    or total > 64000000
                ):
                    raise ValueError("Unexpected archive contents")
                p = Path(tmp).joinpath(*parts)
                if m.isdir():
                    p.mkdir(mode=0o700, parents=True, exist_ok=True)
                else:
                    p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with archive.extractfile(m) as reader, p.open("xb") as out:
                        out.write(reader.read())
        for domain in ("finance", "daily_life"):
            base = Path(tmp) / kind / domain
            required = (
                ("manifest.json", "integrity.json", "inventory.json")
                if kind == "sources"
                else ("splits/train_r.txt",)
            )
            if not all((base / f).is_file() for f in required):
                raise ValueError("Missing input material")
        (Path(tmp) / kind).rename(target)
    return target


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("sources", "holdout"))
    parser.add_argument("--from-dir", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    a = parser.parse_args(argv)
    print(install(a.from_dir, a.dest, a.kind))


if __name__ == "__main__":
    main()
