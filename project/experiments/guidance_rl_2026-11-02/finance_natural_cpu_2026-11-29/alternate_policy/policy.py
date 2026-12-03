"""Load untouched local instruction weights; use sampler and parser from the original CPU arm."""
from pathlib import Path
import hashlib
import json
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import natural
from natural import ROOT,HERE,write

BASE=ROOT/"workAmazon/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
META=ROOT/"workAmazon/llamafactory/merged/Qwen2.5-1.5B-Instruct_gsm8k_256_lora_lr1e-4_gas1_rank8_warmup0.02"
NAME="Qwen2.5-1.5B-Instruct-CPU-FP32"


class Direct(natural.LocalChat):
    def __init__(self,path=BASE,meta=META,threads=4):
        import torch
        from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer,GenerationConfig
        from types import SimpleNamespace
        torch.set_num_threads(threads)
        if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
        self.torch=torch
        self.tok=AutoTokenizer.from_pretrained(meta,local_files_only=True)
        config=AutoConfig.from_pretrained(meta,local_files_only=True)
        generation=GenerationConfig.from_pretrained(meta,local_files_only=True) if path!=BASE else GenerationConfig.from_model_config(config)
        self.model=AutoModelForCausalLM.from_pretrained(path,config=config,generation_config=generation,dtype=torch.float32,local_files_only=True,attn_implementation="sdpa").eval()
        if self.model.get_input_embeddings().weight.shape[0]<len(self.tok):
            raise ValueError("Tokenizer ids exceed model embedding vocabulary")
        self.chat=SimpleNamespace(completions=self)
        self.turns=[];self.stop=None


def fingerprint():
    from safetensors import safe_open
    weights=BASE/"model.safetensors"
    with safe_open(weights,framework="np") as a,safe_open(META/"model.safetensors",framework="np") as b:
        keys=a.keys()
        if set(keys)!=set(b.keys()) or any(a.get_slice(k).get_shape()!=b.get_slice(k).get_shape() for k in keys):
            raise ValueError("Metadata reference architecture mismatch")
        dtype=a.get_slice("model.embed_tokens.weight").get_dtype()
    paths=[META/n for n in ("config.json","tokenizer.json","tokenizer_config.json","merges.txt","vocab.json")]
    return dict(original_weight_file=str(weights),weight_blob=weights.resolve().name,bytes=weights.stat().st_size,
                loaded_weight_dtype=dtype,kernel_parameter_dtype="float32",tensor_shapes_matched=len(keys),
                metadata_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def toy():
    p=Direct(threads=2)
    old=natural.N_TOKENS;natural.N_TOKENS=96
    tool={"type":"function","function":{"name":"lookup_room_hours","description":"Look up today's opening time for the specified room code.",
          "parameters":{"type":"object","properties":{"room_code":{"type":"string","description":"Given room identifier."}},"required":["room_code"],"additionalProperties":False}}}
    data=[]
    try:
        for i,(user,correct) in enumerate((("What time does room B17 open today?","B17"),("What's today's opening time for room K42?","K42"),("What is two plus two?",None))):
            p.begin(12971+i)
            msg=p.respond([{"role":"system","content":"Answer the user's question. You have access to a room schedule."},{"role":"user","content":user}],[tool])
            calls=[(c.function.name,json.loads(c.function.arguments)) for c in msg.tool_calls]
            hit=any(n=="lookup_room_hours" and args=={"room_code":correct} for n,args in calls) if correct else not calls and ("4" in msg.content or "four" in msg.content.lower())
            data.append(dict(prompt=user,passed=hit,calls=calls,turn=p.turns[0]))
    finally:natural.N_TOKENS=old
    gate=any(r["passed"] for r in data[:2]) and data[2]["passed"]
    write(D/"capability.json",dict(passed=gate,checks=data,model=fingerprint()))
    print("local capability",gate,[r["passed"] for r in data],flush=True)


if __name__=="__main__":toy()
