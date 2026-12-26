"""Numerical guard for the frozen 0.5.12 wheel, private to G04 service processes."""

import hashlib
from importlib.util import find_spec
from pathlib import Path

from sources_g02 import check

PIN = "17d94980934beec1ff65c086f17b4144fc1f683eccf339579f9364053f470854"
TARGET = "x = hashed.to(torch.float64) / torch.iinfo(torch.uint32).max"
LIMITED = "x = (hashed.to(torch.float64) / torch.iinfo(torch.uint32).max).clamp_(max=1.0 - 2.0**-32)"


def sampler(root=None):
    if root is None:
        root = Path(find_spec("sglang").origin).resolve().parent
    source = (root / "srt/layers/sampler.py").read_bytes()
    check(
        hashlib.sha256(source).hexdigest() == PIN and source.count(TARGET.encode()) == 1,
        "unexpected sglang 0.5.12 sampler",
    )
    # The largest uint32 gives U=1 and Gumbel=+inf. On a forbidden token
    # the masked score can then be NaN. All smaller uint32 values are unchanged.
    return root, source.replace(TARGET.encode(), LIMITED.encode())


def service_path(directory, root=None):
    """Build a temporary package view. Never write to the installed library.
    Scheduler subprocesses spawned by SGLang inherit this same import path.
    """
    root, guarded = sampler(root)
    here = directory / "sglang"
    for child in ("srt", "layers", "sampler.py"):
        here.mkdir(mode=0o700)
        for p in root.iterdir():
            if p.name not in {child, "__pycache__"}:
                (here / p.name).symlink_to(p)
        here = here / child
        root = root / child
    here.write_bytes(guarded)
    return str(directory)
