import json
import math
import os

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from data import HERE, ROOT, LETTERS, contexts, digest


def main():
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    cfg=json.loads((HERE.parent/"adaptive28_2026-11-04/training_config_v5.json").read_text())
    path=cfg["model_path"]
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation="sdpa",local_files_only=True).eval()
    lm=model.model.language_model
    ids=[tokenizer.encode(c,add_special_tokens=False) for c in LETTERS]
    assert all(len(t)==1 for t in ids)
    allowed=torch.tensor([t[0] for t in ids],device="cuda")
    head=model.get_output_embeddings().weight[allowed]
    features=[]; priors=[];keys=[]; lengths=[]
    with torch.inference_mode():
        for task in contexts():
            for item in task["items"]:
                tokens=tokenizer(item["prompt"],return_tensors="pt").input_ids.to("cuda")
                h=lm(input_ids=tokens,use_cache=False).last_hidden_state[0,-1]
                priors.append((head.float() @ h.float()).cpu().numpy())
                features.append((h.float()/math.sqrt(h.numel())).cpu().numpy())
                lengths.append(tokens.shape[-1]); keys.append(digest(item["prompt"]))
    np.savez_compressed(HERE/"qwen_features.npz",features=np.array(features),priors=np.array(priors),keys=keys)
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(),items=len(keys),min_len=min(lengths),max_len=max(lengths),token_ids=ids,base=path,job=os.getenv("JOB_ID"))),flush=True)

if __name__=="__main__":
    main()
    from train import train
    for source in ("gold","matched_gold","table"):
        train(contexts(),"qwen",source)
