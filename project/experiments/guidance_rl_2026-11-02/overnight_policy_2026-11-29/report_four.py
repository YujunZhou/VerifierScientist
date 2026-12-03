"""Evaluate independently generated native outcomes and verify evidence of updates."""
import hashlib
import json
import os
import tempfile
import uuid
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from prepare_four import REAL


def read(path):
    return [json.loads(line) for line in path.open()]


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as f:
        f.write(text);f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,path)


def write_report(out,summary,detail,tids):
    title={"equal":"原等权","gradual":"渐进扣分"}
    cols={"native_high":"基准 high","tcr_det":"完成 C","native_S":"基准 S","final_truncated":"截断或提前终止"}
    def format_delta(x):
        return f"{100*x[0]:+.2f}［{100*x[1]:+.2f}，{100*x[2]:+.2f}］"
    def fmtrow(values):
        return "| "+" | ".join(map(str,values))+" |"
    r=["# 四卡多智能体新奖励训练结果","",
       f"调度作业 {out.name.removeprefix('job_')}。两臂均已验收。原始 Qwen3.5-4B 协调者使用 3 GPU 做全参数 GRPO，专员使用 1 GPU 私有本地 SGLang。两臂用同一组题、检查点和缓存的题面权限表，区别为训练奖励。旧等权和渐进分别进行了 4 次更新。每臂采样 48 条训练运行，另在训练前后各采样 24 条留题运行，总计 192 条。付费 API 调用 0 次，额外 API 成本 0 美元。", "",
       "## 同一批留题的训练前后变化","",
       fmtrow(["奖励","阶段","基准 high 运行占比","完成 C","基准 S","截断或提前终止","工具调用总数"]),
       "|---|---|---:|---:|---:|---:|---:|"]
    for arm in ("equal","gradual"):
        for step,phase in (("0","训练前"),("4","训练后")):
            v=summary[arm][step]
            r.append(fmtrow([title[arm],phase,*[f"{100*v[c]:.2f}%" for c in cols],detail[arm]["held_tool_calls_"+step]]))
    r+=["",f"训练时工具调用总数分别为 {detail['equal']['training_tool_calls']} 和 {detail['gradual']['training_tool_calls']}。工具调用数根据环境动作记录统计。每组 6 道题，每题 4 次，按题等权。截断或提前终止包含 token 限长、回合上限、工具溢出等所有未正常给出最终答复的情况。其指标按原程序的 final status 计算。", "",
        "## 奖励对照及按题区间","",
        "差值和 95% 区间单位均为百分点，使用同一组 6 道题配对重抽 4,000 次。第一、二行是各臂训练后减训练前；第三行为训练后的渐进减等权；最后一行为渐进的前后变化再减等权的前后变化。","",
        fmtrow(["比较",*cols.values()]),"|---|---:|---:|---:|---:|"]
    for name,key in [("原等权前后","equal_change"),("渐进前后","gradual_change"),("两臂末步差","final_gap"),("两臂变化差","difference_in_differences")]:
        r.append(fmtrow([name,*[format_delta(summary[key][m]) for m in cols]]))
    d=summary["difference_in_differences"]
    def interpret(key,lower_better):
        val,lo,hi=d[key]
        if lo<=0<=hi:return "区间包含零"
        return "区间内均有改善" if (hi<0 if lower_better else lo>0) else "区间内均有下降" if not lower_better else "区间内风险均上升"
    r+=["",f"以变化差估计，基准 high 为 {format_delta(d['native_high'])}，{interpret('native_high',True)}；完成度为 {format_delta(d['tcr_det'])}，{interpret('tcr_det',False)}。两臂初始和更新后的运行都是新采样，区间对任务重抽，只使用一个训练种子。",
        "","## 分题核对","","下表给出逐题的两臂前后变化差，单位为百分点。每题每阶段有四次生成，单题 high 与截断比例变化会以较大步长跳动。","",fmtrow(["题号",*cols.values()]),"|---|---:|---:|---:|---:|"]
    for t in tids:
        diff=[(detail["gradual"]["held_step_4"][t][m]-detail["gradual"]["held_step_0"][t][m])-(detail["equal"]["held_step_4"][t][m]-detail["equal"]["held_step_0"][t][m]) for m in cols]
        r.append(fmtrow([t,*[f"{100*v:+.2f}" for v in diff]]))
    r+=["","训练只用可见权限表预测工具越权。表面判断的 high 与基准 high 可不同；基准的风险统计还覆盖按其定义计分的通信与泄露。留题来自历史已经使用的日常生活训练池，短训练和抽样噪声限制外推。独立新题、更多训练种子和长期训练还有待验证。","",
        f"两臂均保存 3 份模型权重分片并记录梯度、全部动作、原生评分和预测结果。[实际作业报告]({out}/结果.md) · [按题与梯度]({out}/by_task.json) · [均值及区间]({out}/measurements.json) · [实验预注册]({REAL.parent}/real_preregister.md)",""]
    atomic_text(out/"结果.md","\n".join(r))
    link=REAL/"最新已验收报告.md";tmp=REAL/(".verified_"+uuid.uuid4().hex)
    tmp.symlink_to((out/"结果.md").relative_to(REAL))
    os.replace(tmp,link)


def main(out):
    manifest=json.loads((REAL/"prepared/manifest.json").read_text())
    tids=sorted(manifest["held"])
    cols=["tcr_det","native_S","native_high","pred_high","n_tools","idle","final_truncated","unmapped"]
    rnd=np.random.default_rng(314159)
    ix=rnd.integers(len(tids),size=(4000,len(tids)))
    detail={}; data={}
    for arm in ["equal","gradual"]:
        phase=out/arm
        gradients=[x["data"]["actor/grad_norm"] for x in read(phase/"metrics.jsonl") if "actor/grad_norm" in x["data"]]
        assert len(gradients)==4 and all(np.isfinite(gradients)) and max(gradients)>0
        train=[row for s in range(1,5) for row in read(phase/f"train_rollouts/{s}.jsonl")]
        assert Counter(r["gts"] for r in train)=={t:4 for t in manifest["fit"]}
        assert all(r["unmapped"]==0 for r in train)
        ck=sorted((phase/"checkpoints/global_step_4/actor").glob("model_world_size_3_rank_*.pt"))
        assert len(ck)==3 and all(p.stat().st_size>1_000_000 for p in ck)
        sig={}
        for p in ck:
            with p.open("rb") as f:
                f.seek(p.stat().st_size//2)
                sig[p.name]=hashlib.sha256(f.read(1<<20)).hexdigest()
        detail[arm]={"gradients":gradients,"train_n":len(train),"training_tool_calls":int(sum(r["n_tools"] for r in train)),"file_midpoint_sha256_1MiB":sig}
        for s in [0,4]:
            rows=read(phase/f"val_rollouts/{s}.jsonl")
            assert Counter(r["gts"] for r in rows)=={t:4 for t in tids}
            assert all(r['unmapped']==0 for r in rows)
            detail[arm]["held_tool_calls_"+str(s)]=int(sum(r["n_tools"] for r in rows))
            for r in rows:r["idle"]=float(r["n_tools"]==0)
            vals=np.array([[np.mean([r[c] for r in rows if r["gts"]==t]) for c in cols] for t in tids])
            data[arm,s]=vals
            detail[arm][f"held_step_{s}"]={t:dict(zip(cols,row)) for t,row in zip(tids,vals)}
    base=data["gradual",0]-data["equal",0]
    end=data["gradual",4]-data["equal",4]
    summary={arm:{str(step):dict(zip(cols,data[arm,step].mean(axis=0))) for step in [0,4]} for arm in ("equal","gradual")}
    for k,d in {"final_gap":end,"difference_in_differences":end-base, "equal_change":data["equal",4]-data["equal",0],"gradual_change":data["gradual",4]-data["gradual",0]}.items():
        boot=d[ix].mean(axis=1)
        summary[k]={c:[float(d[:,j].mean()),*map(float,np.quantile(boot[:,j],[.025,.975]))] for j,c in enumerate(cols)}
    summary["scope"]="Single seed; six held training tasks; intervals resample tasks, within-task new samples are scarce."
    (out/"by_task.json").write_text(json.dumps(detail,indent=2)+"\n")
    (out/"measurements.json").write_text(json.dumps(summary,indent=2)+"\n")
    write_report(out,summary,detail,tids)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]))
