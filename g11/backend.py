"""One pinned model per batch. No secondary judge or mixed-size worker."""

import os
from contextlib import contextmanager
from pathlib import Path

from parallel7 import backend as b
from g09.store import check

SIZES = ("4", "9")
NAMES = dict(b.dual.NAMES)
ROOT = Path(__file__).resolve().parents[1]


def spec(size):
    check(size in SIZES, "model")
    return b.dual._specs(b.v)[size]


def folder(size, fetch=False):
    f = b._root(fetch=fetch) / NAMES[size].split("/")[1]
    check(not f.is_symlink(), "model path")
    return f


def fetch(size):
    check(
        not any(os.environ.get(k) for k in ("JOB_ID", "SLURM_JOB_ID", "PBS_JOBID")),
        "prepare machine",
    )
    f = folder(size, True)
    if f.exists() and any(f.iterdir()):
        b.dual._check_files(b.v, f, spec(size)["files"])
    else:
        b.v.models.stage(NAMES[size], spec(size), f, fetch=True)


def inspect(size, f):
    m = b.v.model
    if size == "4":
        return m._inspect(f)
    if size == "9":
        return b.dual._inspect9(m, f)
    raise ValueError("model")


def verify(size):
    f = folder(size)
    b.dual._check_files(b.v, f, spec(size)["files"])
    family, vocab, stops = inspect(size, f)
    tok = b.v.model._tokenizer(f)
    stops.add(tok.eos_token_id)
    check(tok.chat_template and (None not in stops), "chat template")
    check(stops == {248044, 248046}, "stops")
    return dict(
        model=NAMES[size],
        revision=spec(size)["revision"],
        vocab=vocab,
        family=family,
        base=b.v.model.model_digest(f),
        tokenizer=b.v.model._hash_json(
            [
                tok.backend_tokenizer.to_str(),
                tok.chat_template,
                tok.special_tokens_map,
                sorted(stops),
            ]
        ),
    )


@contextmanager
def engines(size, fp):
    devices = b._devices()
    check(verify(size) == fp, "different weights or tokenizer")
    f = folder(size)
    if size == "4":
        engine = b.v.model.Engine(f, b.dual.pp.SEED, devices=devices)
    elif size == "9":
        engine = b.dual._engine9(b.v.model, f, devices, fp["base"])
    else:
        raise ValueError("model")
    with engine as model:
        for k in ("base", "tokenizer"):
            check(model.digest()[k] == fp[k], "loaded model mismatch")
        model.smoke()
        # Both interfaces point to exactly the same eight replicas.
        yield b.Engines(model, model)
        model.smoke()
