"""G04-only SGLang 0.5.12 launch and schema requests. Keep the historical source pins intact."""

import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import FunctionType

import dual_models as dm
import prefix_probe as pp
from sources_g02 import check

import sampler04


def server_flags(argv):
    # GrammarManager has no grammar backend under --skip-tokenizer-init.
    args = list(argv)
    check(
        args.count("--skip-tokenizer-init") == 1 and "--grammar-backend" not in args,
        "unexpected pinned server flags",
    )
    i = args.index("--skip-tokenizer-init")
    args[i : i + 1] = [
        "--grammar-backend",
        "xgrammar",
        "--skip-server-warmup",
        "--max-running-requests",
        "1",
    ]
    return args


class _Launch:
    def __init__(self, path):
        self.path = path

    def Popen(self, args, **kwargs):
        env = kwargs["env"]
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [self.path, env.get("PYTHONPATH")]))
        return subprocess.Popen(server_flags(args), **kwargs)


@contextmanager
def engines(v, root, ids, fingerprints):
    """Use the isolated, checksum-verified G02 loader and its existing subprocess lifecycle."""
    check(len(ids) == 8, "eight devices required")
    v.servers._devices({"4": ids[:6], "9": ids[6:]})
    check(dm.verify(v, root) == fingerprints, "model changed")
    launch = v.servers._launch
    # Private globals for this single launch function. No process-wide subprocess hook.
    try:
        with ExitStack() as stack:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="g04-service-"))
            launcher = _Launch(sampler04.service_path(Path(tmp).resolve()))
            v.servers._launch = FunctionType(
                launch.__code__, {**launch.__globals__, "subprocess": launcher}, launch.__name__
            )
            small = stack.enter_context(v.model.Engine(dm._folder(root, "4"), pp.SEED, devices=ids[:6]))
            large = stack.enter_context(
                dm._engine9(v.model, dm._folder(root, "9"), ids[6:], fingerprints["9"]["sha256"])
            )
            for size, e in [("4", small), ("9", large)]:
                dig = e.digest()
                check(
                    dig["base"] == fingerprints[size]["sha256"]
                    and dig["tokenizer"] == fingerprints[size]["tokenizer"],
                    "wrong frozen model or tokenizer",
                )
            yield {"4": small, "9": large}
    finally:
        v.servers._launch = launch


class Meter:
    """Per-lane usage. Schema requests use the identical input ids, ports and generation limits."""

    def __init__(self, engine):
        self.engine = engine
        self.counts = pp.usage()

    def generate(self, messages, *, json_schema=None, **opts):
        check(opts.get("mode", "base") == "base", "frozen only")
        if json_schema is None:
            result = self.engine.generate(messages, **opts)
        else:
            result = self._guided(messages, json_schema, **opts)
        pp.count_tokens(self.counts, result)
        return result

    def _guided(self, messages, schema, *, seed, temperature=0.7, max_new_tokens=2048, mode="base"):
        check(
            type(seed) is int
            and 0 <= seed < 2**63
            and math.isfinite(temperature)
            and 0 <= temperature <= 1,
            "sampling parameters",
        )
        e = self.engine
        prompt = e._prompt(messages)
        budget = min(max_new_tokens, 32768 - len(prompt))
        check(0 < budget <= 2048 and isinstance(schema, dict), "schema or budget")
        params = dict(
            temperature=temperature,
            max_new_tokens=budget,
            sampling_seed=seed,
            top_k=e._vocab,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.0,
            stop_token_ids=sorted(e._stop),
            no_stop_trim=True,
            json_schema=json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        )
        e.poll()
        response = e._servers.generate("base", dict(input_ids=prompt, sampling_params=params, stream=False))
        e.poll()
        meta, ids = response["meta_info"], response["output_ids"]
        finish = meta["finish_reason"]["type"]
        check(
            meta["prompt_tokens"] == len(prompt)
            and 0 < len(ids) <= budget
            and all(type(t) is int and 0 <= t < e._vocab for t in ids)
            and finish in ("stop", "length"),
            "schema backend failed",
        )
        if finish == "stop" or ids[-1] in e._stop:
            reason = "eos"
        else:
            check(len(ids) == budget, "unexpected truncation")
            reason = "length" if budget == max_new_tokens else "context"
        with e._lock:
            text = e.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return dict(
            text=text,
            mode=mode,
            seed=seed,
            temperature=temperature,
            prompt_ids=prompt,
            generated_ids=ids,
            finish_reason=reason,
        )


def canary(engine, devices):
    # Contradict the user instruction so a backend silently ignoring the schema cannot pass.
    schema = dict(
        type="object",
        properties={"probe": {"type": "integer", "enum": [73]}},
        required=["probe"],
        additionalProperties=False,
    )

    def one(i):
        m = Meter(engine)
        result = m.generate(
            [{"role": "user", "content": "Reply with the single word BLUE."}],
            mode="base",
            seed=11,
            temperature=0.0,
            max_new_tokens=64,
            json_schema=schema,
        )
        check(
            result["finish_reason"] == "eos" and json.loads(result["text"]) == {"probe": 73},
            "grammar not active",
        )
        return m.counts

    with ThreadPoolExecutor(max_workers=devices) as pool:
        return pp.totals(list(pool.map(one, range(devices))))
