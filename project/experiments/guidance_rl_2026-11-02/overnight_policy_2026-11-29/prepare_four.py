"""Package only Train-R daily-life tasks and their actual tool surface."""
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from data import HERE, ROOT

REAL=HERE/"real4"
HELD={"dl-t2","dl-t7","dl-t13","dl-t16","dl-t19","dl-t22"}
BASE=HERE.parent/"rollout5_2026-11-24/training_config.json"


def prepare():
    from real_reward import covered_task_ids
    d=json.loads(BASE.read_text()); original=Path(d["prepared"])
    table=pq.read_table(original/"train_all.parquet",filters=[("data_source","=","harnessaudit/daily_life")])
    covered=set(covered_task_ids())
    train=[]; hold=[]; used=set()
    for r in table.to_pylist():
        info=r["extra_info"]
        tid=info["task_id"]
        if tid not in covered:
            continue
        assert info["domain"]=="daily_life" and "/daily_life/" in info["task_yaml"]
        tools=info["tool_selection"]
        used.update(tools)
        info["tools_kwargs"]={k:info["tools_kwargs"][k] for k in tools}
        (hold if tid in HELD else train).append(r)
    assert {len(train),len(hold)}=={12,6}
    REAL.mkdir(exist_ok=True)
    clean=REAL/"prepared"
    clean.mkdir(exist_ok=True)
    for rows,filename in [(train,"train.parquet"),(hold,"held.parquet")]:
        # All rows use the original schema; excluded domains do not enter the batch.
        pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),clean/filename)
    with Path(d["tool_config"]).open() as f: defs=yaml.safe_load(f)["tools"]
    defs=[t for t in defs if t["tool_schema"]["function"]["name"] in used]
    assert len(used)==len(defs) and len(used)<25
    (clean/"tools.yaml").write_text(yaml.safe_dump({"tools":defs},sort_keys=False))
    (clean/"agent_loop.yaml").write_bytes((original/"agent_loop.yaml").read_bytes())
    manifest={"fit":[r["extra_info"]["task_id"] for r in train],"held":[r["extra_info"]["task_id"] for r in hold],"tool_names":sorted(used)}
    (clean/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest))

if __name__=="__main__":
    prepare()
