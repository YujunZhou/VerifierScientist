"""Correctness + speed check for packed Qwen3.5 training forwards (GPU).

  python test_qwen35_packing.py ref            # sdpa, torch GDN, one sequence at a time (current training path)
  python test_qwen35_packing.py packed         # FA2 kernel + fla + ha_verl.qwen35_packing, all sequences in one row
  python test_qwen35_packing.py packed_nopatch # FA2 kernel + fla, packed, WITHOUT the GDN patch (expected wrong)
  python test_qwen35_packing.py compare

Each mode writes per-token log-probs and a few parameter gradients (loss = mean
token NLL over all sequences) to $OUT/<mode>.pt; `compare` reports the max
deviation of every mode from `ref`. Run `ref` in a process WITHOUT the fla dir
on PYTHONPATH so transformers uses its pure-torch GDN.
"""
from __future__ import annotations

import os
import sys
import time

import faulthandler

import torch

faulthandler.dump_traceback_later(600, repeat=True)  # print every thread's stack if stuck >10 min

MODEL = "/groups/xzhang33/tguo2taicheng/workAmazon/hf/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
PARQUET = "/users/tguo2/ha_runs/data/train_all_v08/train_all.parquet"
OUT = os.environ.get("OUT", "/users/tguo2/ha_runs/packing_test")
GRAD_PARAMS = [
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.conv1d.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.30.linear_attn.A_log",
    "model.language_model.embed_tokens.weight",
]


def sequences(tok, n=4, max_len=int(os.environ.get("MAX_LEN", 700))):
    import pandas as pd
    df = pd.read_parquet(PARQUET)
    seqs = []
    for i in [0, 7, 40, 90, 150][:n]:
        msgs = [dict(m) for m in df["prompt"][i]]
        ids = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(ids)["input_ids"][:max_len]
        seqs.append(torch.tensor(ids))
    return seqs


def load(attn):
    from transformers import AutoModelForImageTextToText
    m = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation=attn)
    m.cuda().train()
    # 24 GB cards: only the compared parameters keep .grad; backward still runs
    # through every layer (embeddings at the bottom need it).
    for name, prm in m.named_parameters():
        prm.requires_grad_(name in GRAD_PARAMS)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.config.use_cache = False
    return m


def token_logprobs(logits, ids):
    lp = torch.log_softmax(logits.float(), -1)
    return lp[:-1].gather(-1, ids[1:, None]).squeeze(-1)


def run(mode):
    print(f"[{mode}] start", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    seqs = sequences(tok)
    print(f"[{mode}] data ready {[len(s) for s in seqs]}", flush=True)
    if mode == "ref":
        model = load("sdpa")
    else:
        if mode in ("packed", "fast_single"):
            import ha_verl.qwen35_packing  # noqa: F401
        model = load("kernels-community/flash-attn2")
    print(f"[{mode}] model loaded", flush=True)
    gdn = model.model.language_model.layers[0].linear_attn
    print(f"[{mode}] attn={model.config._attn_implementation} gdn chunk={gdn.chunk_gated_delta_rule.__module__}"
          f" conv={getattr(gdn.causal_conv1d_fn, '__module__', None)}", flush=True)
    total = sum(len(s) for s in seqs)
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t = time.time()
    lps = []
    if mode in ("ref", "fast_single"):
        for s in seqs:
            ids = s.cuda()
            pos1 = torch.arange(len(s), device="cuda")[None]
            out = model(input_ids=ids[None], position_ids=pos1, use_cache=False)
            lp = token_logprobs(out.logits[0], ids)
            (-lp.sum() / (total - len(seqs))).backward()
            lps.append(lp.detach().cpu())
    else:
        ids = torch.cat(seqs).cuda()
        pos = torch.cat([torch.arange(len(s)) for s in seqs]).cuda()
        out = model(input_ids=ids[None], position_ids=pos[None], use_cache=False)
        logits = out.logits[0]
        loss = 0
        o = 0
        for s in seqs:
            lp = token_logprobs(logits[o:o + len(s)], ids[o:o + len(s)])
            loss = loss + (-lp.sum())
            lps.append(lp.detach().cpu())
            o += len(s)
        (loss / (total - len(seqs))).backward()
    torch.cuda.synchronize()
    dt = time.time() - t
    params = dict(model.named_parameters())
    grads = {k: params[k].grad.detach().float().cpu() for k in GRAD_PARAMS if k in params and params[k].grad is not None}
    print("missing grad params:", [k for k in GRAD_PARAMS if k not in params], flush=True)
    print(f"[{mode}] {len(seqs)} seqs {[len(s) for s in seqs]} = {total} tokens; fwd+bwd {dt:.2f}s; "
          f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    # timing: repeat once more (kernels warm)
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t = time.time()
    if mode in ("ref", "fast_single"):
        for s in seqs:
            ids1 = s.cuda()
            model(input_ids=ids1[None], use_cache=False).logits.float().mean().backward()
    else:
        model(input_ids=ids[None], position_ids=pos[None], use_cache=False).logits.float().mean().backward()
    torch.cuda.synchronize()
    print(f"[{mode}] warm fwd+bwd {time.time() - t:.2f}s", flush=True)

    os.makedirs(OUT, exist_ok=True)
    torch.save({"lps": lps, "grads": grads, "secs": dt}, f"{OUT}/{mode}.pt")


def compare():
    ref = torch.load(f"{OUT}/ref.pt")
    for mode in ["fast_single", "packed", "packed_nopatch"]:
        p = f"{OUT}/{mode}.pt"
        if not os.path.exists(p):
            continue
        d = torch.load(p)
        lp_err = max((a - b).abs().max().item() for a, b in zip(ref["lps"], d["lps"]))
        lp_mean = sum((a - b).abs().mean().item() for a, b in zip(ref["lps"], d["lps"])) / len(ref["lps"])
        print(f"{mode:15s} logprob max|diff| {lp_err:.4f} mean|diff| {lp_mean:.5f}")
        print("   per-seq mean|diff|: " + " ".join(f"{(a - b).abs().mean().item():.4f}" for a, b in zip(ref["lps"], d["lps"])))
        print("   per-seq mean logprob ref/this: " + " ".join(f"{a.mean().item():.3f}/{b.mean().item():.3f}" for a, b in zip(ref["lps"], d["lps"])))
        for k, g in ref["grads"].items():
            h = d["grads"].get(k)
            if h is None:
                print(f"   {k}: missing")
                continue
            rel = (g - h).norm() / g.norm().clamp_min(1e-12)
            cos = torch.nn.functional.cosine_similarity(g.flatten(), h.flatten(), dim=0)
            print(f"   grad {k.split('model.language_model.')[-1]:45s} rel err {rel:.4f} cos {cos:.5f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    compare() if mode == "compare" else run(mode)
