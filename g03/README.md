# G03.1 · 4B 与 9B 独立对照

本页用于单独执行 G03。若两批都未建，直接使用[联合入口](../coordination/HANDOFF.md)。G03 不读取 G02 的结果，不修改旧作业或批次。**每台 8 卡，前 4 张为 4B，后 4 张为 9B**，每张卡一个原版 SGLang TP1 副本，每台最多 8 个并发配对块。Router 和 Worker 均冻结。

[设计与自动追加](DESIGN.md) · [分配及共享盘](../docs/DISPATCH.md) · [模型和环境](../docs/PREPARATION.md) · [回传](../docs/SYNC.md)

## 准备

在固定版本仓库根目录运行。准备机激活项目 Python 3.11 环境后可联网获取官方未量化模型。若两份权重已在，直接 verify。计算节点禁用外网。

```bash
set -euo pipefail
umask 077
export MODELS=/private/models
python g03/dual_models.py plan
python g03/dual_models.py fetch --root "$MODELS"
python g03/dual_models.py verify --root "$MODELS"
```

模型目录为 `$MODELS/Qwen3.5-4B`、`$MODELS/Qwen3.5-9B`。分别按[旧 4B 清单](../scripts/models.lock.json)与[9B 清单](qwen9.lock)校验，无需 Qwen3-8B。已有非空目录不会自动覆盖。下载中断时保留残留目录，改用干净的模型父目录或由存储负责人隔离本次残留后重试，不能覆盖其他运行使用的模型。

在所有机器上保持代码、模型、依赖、路径一致。OUT 为同一 POSIX 共享盘上尚不存在的绝对路径，不能嵌套在任何其他批次中。用本批私有的本机 scratch 作 TMPDIR。先核对跨机 flock、硬链接及原子目录创建。

```bash
export MODELS=/private/models
export OUT=/shared/private/vs-g03-01
export NODES=12
# 无需 GPU，只执行一次
bash g03/g03.sh prepare
```

只做无权重自检用 `bash g03/g03.sh test`。prepare 已包含自检，还校验来源和两份权重、分词器与对话模板。出现 PREPARED 后开始推理。已有 OUT 使用原版本和状态检查，不重复 prepare。

## 分配与启动

NODES 为计划整机组数 1–12，优先同型 H100 或 H200。每节点只启动一次，调度器显式提供 8 个不同的独占 CUDA_VISIBLE_DEVICES。每台都按上面设置环境。不要从同一台重复启动两个节点号。

- Slurm 已有分配时，在分配内执行一次 `bash g03/g03.sh slurm`。正常结束自动汇总。
- 独立节点任务逐台执行 `bash g03/g03.sh node "$GROUP_INDEX"`。独立设置节点号 0 至 NODES 减一。确认所有节点正常退出后在同环境执行一次 `bash g03/g03.sh collect`。

启动时每个模型分别在温度 0 和 0.7 下发出各 8 个同种短请求，校验模型内跨副本一致。每组领取独立前缀。主批 320 块。仅在满足[预定分支](DESIGN.md)时增加 192 块。无训练、无真实工具或外部服务。

## 运行与恢复

1. `bash g03/g03.sh status` 显示批次、已发布前缀、决定、故障、计量和是否封存。已发布块仍需节点回执。没有最终包不能只凭计数判定完成。
2. `touch "$OUT/PAUSE"` 暂停领取，当前块完成后退出。先确认所有本批进程已结束。明确恢复时移走本批 PAUSE 文件，再从原目录、原提交启动。只剩少数任务时可减少节点数，编号仍从 0 起。
3. 故障保留现场，检查 stage、异常类型、共享锁、环境、端口、设备和模型版本。**仅在所有 G03 进程已退出后**运行 `bash g03/g03.sh recover --all-stopped`。恢复会隔离未验收块和旧决定依赖的追加结果，保留已确认块与历史代价。修正技术故障后用相同 OUT 继续，不手改锁、摘要和结果。重复同一故障、摘要不符或文件损坏时保留现场并反馈。
4. 收到 complete 或 complete_after_retry 后只私下交回本批 `$OUT/return.zip` 和分配记录，已封存的包不重写。返回包只有两份统计 JSON，禁止外发原始工作目录。
