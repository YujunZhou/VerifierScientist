"""Install only the immutable runtime files selected for the current G06 queue.
The original cross-domain startup checks still run once in the fleet preflight.
"""

import hashlib
import tarfile

import sources_g02 as old
from sources_g02 import check


def project_subset(v, repo, rows, tmp=None):
    if not rows:
        return
    check(len({r.split for r in rows.values()}) == 1, "no mixed queue")
    expected = old.needed(v, rows, runtime=True)
    planned = old.plan(v)
    check(
        all(
            r.alias == a and (r.domain, r.key, r.split) == (m.domain, m.key, m.split)
            for a, r in rows.items()
            for m in [planned[a]]
        ),
        "invalid task alias",
    )
    if all(r.split == "T" for r in rows.values()):
        check(not any("/security/" in x for x in expected), "no T safety")
    bundle = repo / "bundles" / "sources.tar.gz"
    check(
        bundle.is_file()
        and not bundle.is_symlink()
        and bundle.stat().st_size <= 64000000
        and v.unpack.checksum(repo / "bundles", "sources") == old.SHA,
        "bundle",
    )
    with bundle.open("rb") as raw:
        check(hashlib.file_digest(raw, "sha256").hexdigest() == old.SHA, "bundle digest")
        raw.seek(0)
        seen = set()
        total = 0
        with tarfile.open(fileobj=raw, mode="r:gz") as archive:
            for i, x in enumerate(archive):
                total += x.size
                check(i < 2500 and 0 <= x.size and total <= 64000000, "archive size")
                if x.name not in expected:
                    continue
                check(x.isreg() and not x.issparse() and x.name not in seen, "archive entry")
                seen.add(x.name)
                if tmp is not None:
                    path = tmp / x.name
                    check(path.resolve().is_relative_to(tmp.resolve()), "invalid root")
                    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with archive.extractfile(x) as source, path.open("xb") as dest:
                        dest.write(source.read())
        check(seen == expected, "source coverage")
    if tmp is None:
        return
    for domain in old.DOMAINS:
        base = (tmp / "sources" / domain).resolve()
        check(v.harness.pin(base, domain) == v.harness.NATIVE_SOURCE_PINS[domain], "runtime signature")
        for row in rows.values():
            if row.domain == domain:
                row.folder = base
        code, _ = v.harness._runtime_files(base / "multi_agent", domain)
        v.harness._native(domain, tuple(code.items()))
