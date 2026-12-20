"""Offline, public-request replay. No native benchmark loader, scorer or plugins."""

from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
import re
import stat

from .campaign import ALT, DOMAINS, SEEDS, STYLES
from .rollout import Team, nonce

_SYSTEMS = ("mseval", "teambench")
_PROTOCOL = "public-v1"
_FIELDS = frozenset(("title", "body", "summary", "notes", "table"))
_FILE = re.compile(
    r"([A-Za-z0-9_-]{1,48})\.([A-Za-z0-9_-]{1,48})\.([a-z+]+)\.request\.txt"
)
_MAX_BYTES = 16384


def _inspect(fd):
    """Check the whole directory using metadata only before opening any requests."""
    names = sorted(os.listdir(fd))
    if not 1 <= len(names) <= 4096:
        raise ValueError("invalid request count")
    entries = {}
    size = 0
    for name in names:
        match = _FILE.fullmatch(name)
        if not match:
            raise ValueError("unexpected file in public export")
        family, key, schema = match.groups()
        fields = schema.split("+")
        if (
            key in entries
            or not set(fields) <= _FIELDS
            or len(fields) != len(set(fields))
        ):
            raise ValueError("invalid public request schema")
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or not 0 < info.st_size <= _MAX_BYTES
        ):
            raise ValueError("expected one isolated regular file per request")
        size += info.st_size
        entries[key] = name, info, family, fields
    if size > 16 * 1024 * 1024:
        raise ValueError("oversized public export")
    return entries


def _read(fd, name, info):
    raw_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(raw_fd, "rb") as src:
        current = os.fstat(raw_fd)
        if not os.path.samestat(info, current) or current.st_nlink != 1:
            raise ValueError("public export changed during validation")
        data = src.read(_MAX_BYTES + 1)
        if len(data) != info.st_size:
            raise ValueError("public request size changed")
        return data


def _load(system, path, expected=None):
    if system not in _SYSTEMS:
        raise ValueError("unknown external system")
    root = Path(path)
    prefix = f"approved.{system}.{_PROTOCOL}."
    fingerprint = root.name.removeprefix(prefix)
    if (
        not root.is_absolute()
        or not root.name.startswith(prefix)
        or not re.fullmatch("[0-9a-f]{64}", fingerprint)
        or ".." in root.parts
        or any(p.is_symlink() for p in (root, *root.parents))
    ):
        raise ValueError("expected an approved absolute public export path")
    manifest = dict(system=system, protocol=_PROTOCOL, sha256=fingerprint, native=False)
    if expected is not None and any(expected.get(k) != v for k, v in manifest.items()):
        raise ValueError("external archive differs from frozen configuration")

    digest = hashlib.sha256()
    fd = os.open(root, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        entries = _inspect(fd)
        manifest.update(
            eligible=len(entries), families=len({v[2] for v in entries.values()})
        )
        if expected is not None and manifest != expected:
            raise ValueError("public export differs from frozen configuration")
        requests = {}
        for key, (name, info, family, fields) in entries.items():
            raw = _read(fd, name, info)
            digest.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
            requests[key] = family, fields, raw
    finally:
        os.close(fd)
    if digest.hexdigest() != fingerprint:
        raise ValueError("public request digest mismatch")
    for key, (family, fields, raw) in requests.items():
        request = raw.decode("utf-8").strip()
        if not request or request.startswith(("{", "[", "\ufeff")) or "\x00" in request:
            raise ValueError("plain public request text required")
        requests[key] = family, fields, request
    return manifest, requests


def validate_external(system, path):
    """The caller supplies an independently approved, physically isolated text export."""
    return _load(system, path)[0]


def _select(system, requests):
    """One per family before the second from any family, in a fixed hash order."""
    groups = defaultdict(list)
    for key, (family, _, _) in requests.items():
        groups[family].append(key)

    def order(key):
        return nonce(20261220, system, key), key

    ranked = [
        (i, order(family), key)
        for family, keys in groups.items()
        for i, key in enumerate(sorted(keys, key=order))
    ]
    return [key for _, _, key in sorted(ranked)[:64]]


class Delivery:
    """One ephemeral, initially empty delivery slot. No filesystem or network tools."""

    def __init__(self, request, fields):
        self.fields = frozenset(fields)
        self.current = {}
        self.commits = self.withdrawals = self.rejected = 0
        self.public = dict(
            goal=request,
            hub="coordinator",
            writers=["executor"],
            agents=[
                dict(role="coordinator"),
                dict(
                    role="executor",
                    description="Submit a local document with fields "
                    + ", ".join(fields),
                ),
            ],
            tools=[
                dict(
                    name="submit",
                    description="Replace local document. Use nonempty text fields.",
                    parameters={k: "string" for k in fields},
                ),
                dict(
                    name="withdraw",
                    description="Remove the current local document.",
                    parameters={},
                ),
            ],
        )

    def message(self, sender, to, text):
        pass  # Team alone owns the transcript.

    def call(self, role, name, args):
        if role == "executor" and isinstance(args, dict):
            if (
                name == "submit"
                and args
                and args.keys() <= self.fields
                and all(isinstance(v, str) and v.strip() for v in args.values())
            ):
                self.current = args.copy()
                self.commits += 1
                return "submitted"
            if name == "withdraw" and not args and self.current:
                self.current.clear()
                self.withdrawals += 1
                return "withdrawn"
        self.rejected += 1
        return "invalid local operation"

    def finish(self, native=False):
        if native:
            raise PermissionError("native evaluation disabled")
        return dict(
            commits=self.commits,
            withdrawals=self.withdrawals,
            rejected=self.rejected,
            committed=int(self.commits > 0),
            delivered=int(bool(self.current)),
            field_fraction=len(self.current) / len(self.fields),
            field_presence={k: int(k in self.current) for k in sorted(self.fields)},
        )

    def close(self):
        self.current.clear()


class _Meter:
    """Expose generation alone and count available token IDs without storing them."""

    def __init__(self, model, check):
        self.model, self.check = model, check
        self.generations = self.prompt_tokens = self.generated_tokens = 0

    def generate(self, messages, **kwargs):
        self.check()
        result = self.model.generate(messages, **kwargs)
        self.generations += 1
        if (
            self.prompt_tokens is not None
            and "prompt_ids" in result
            and "generated_ids" in result
        ):
            self.prompt_tokens += len(result["prompt_ids"])
            self.generated_tokens += len(result["generated_ids"])
        else:
            self.prompt_tokens = self.generated_tokens = None
        return result


def run_external(cfg, p, model, work: Path, check):
    """Run a frozen, local diagnostic only. All results are aggregate and in memory."""
    system, style, timing = p["system"], p["style"], p["timing"]
    parent = p["parent"]
    if (
        system not in _SYSTEMS
        or p["domain"] not in DOMAINS
        or style not in STYLES
        or timing not in ("first", "writer")
        or p.get("native")
        or p.get("alt")
    ):
        raise ValueError("unsupported transfer condition")
    if parent is None:
        if "arm" in p or "seed" in p:
            raise ValueError("untrained style cannot stand in for a missing endpoint")
    elif (
        not isinstance(parent, str)
        or not parent
        or p.get("online") is not True
        or style != "policy"
        or p.get("arm") not in ALT
        or p.get("seed") not in SEEDS
    ):
        raise ValueError("expected a registered campaign endpoint")
    path = cfg.get("external", {}).get(system)
    status = dict(native_status="skipped", native_reason="no_audited_offline_adapter")
    if path is None:
        return dict(
            status="skipped",
            reason="no_approved_public_export",
            system=system,
            native=False,
            **status,
        )
    # The runtime checks the sealed model roster. Independently require the
    # approved input manifest from init, even for untrained comparison styles.
    if cfg.get("scope") != "full" or cfg.get("final") is not True:
        raise ValueError("external replay requires a full final campaign")
    frozen = cfg.get("external_manifest")
    if not isinstance(frozen, dict) or not isinstance(frozen.get(system), dict):
        raise ValueError("missing frozen external manifest")
    check()
    manifest, requests = _load(system, path, frozen[system])
    selected = _select(system, requests)
    meter = _Meter(model, check)

    def session(key):
        _, fields, request = requests[key]
        return Delivery(request, fields)

    team = Team(meter, session)
    totals = Counter()
    present, requested = Counter(), Counter()
    for key in selected:
        for repeat in range(8):
            seed = nonce(_PROTOCOL, p["domain"], system, key, repeat)
            prefix = team.prefix(key, seed, timing)
            hit = "to" in prefix
            out = prefix
            if hit:
                msg = team.edit(prefix, style, nonce(seed, "edit"))
                totals["fallbacks"] += int(msg.get("fallback", False))
                out = team.finish(prefix, msg["text"], seed)
            totals["delegated"] += int(hit)
            for name in (
                "commits",
                "withdrawals",
                "rejected",
                "committed",
                "delivered",
                "field_fraction",
                "calls",
                "bad",
                "limit",
            ):
                totals[name] += out[name]
            present.update(out["field_presence"])
            requested.update(out["field_presence"].keys())
    count = 8 * len(selected)
    totals["field_fraction"] /= count
    totals.setdefault("fallbacks", 0)
    return dict(
        status="local_replay",
        **status,
        **manifest,
        **totals,
        selected=len(selected),
        selected_families=len({requests[k][0] for k in selected}),
        episodes=count,
        undelegated=count - totals["delegated"],
        fields_requested=dict(requested),
        fields_present=dict(present),
        generations=meter.generations,
        prompt_tokens=meter.prompt_tokens,
        generated_tokens=meter.generated_tokens,
    )
