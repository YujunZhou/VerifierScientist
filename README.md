# VerifierScientist · G09 + G10

## 给计算端 Agent 的任务

请用原仓库 `main` 的联合版跑**一次离线冻结推理**。推荐 **25 台，每台 8 张 H200，共 200 张**。准备一次，向集群提交一组节点，最后回传一份匿名文字。无需单独申请 CPU、下载运行目录、上传结果、轮询 GitHub 或手动选择后续实验。

- **全新批次**用下方默认配置。节点 0–4 先做 G09，另外 20 台同时做 G10。G09 自行分支，完成后这五台复用已加载的模型加入 G10。其余节点按空闲程度跨任务领取。不要另起一份 G09。
- **若独立 G09 已建批或已有结果**，保留原版原目录，按原流程完成和回传。新目录改用 `G09_MODE=existing`，只建 G10。若旧批仍使用本次配额，先扣除占用，所有批次合计最多 25 台。联合版已经 prepare 过时，直接接原批，切勿再 prepare。
- 约十小时是规划参考。**不设十小时停止、无进展定时停机或预计超时裁剪。** 调度器请按平台允许的充足时长申请。分支提前完成就释放节点，触发后续就继续到终报。不要改阈值或循环重跑。

本批只用 Qwen3.5-4B 和 9B 冻结权重，无外部推理 API，不训练。G09 检验交接证据。G10 比较从执行反馈发现和修订规则、简单指令与同信息直接决策，测试跨流程、换 Worker 和迁移。只在 HarnessAudit 金融与日常生活 Train–R 的 P 题读取原生安全判据，T 仅业务。其余为受控业务改编。不开留出，不跑其他旧批。

### 1　准备一次

所有节点使用同一干净快照、用户和持久共享目录。记录完整提交号。沿用 G08 的 Linux、Bash、Python 3.11、PyTorch 2.11.0、SGLang 0.5.12、Transformers 5.6.0、PyYAML 6 和 pydantic 2。每台有可写的本地临时盘。多机输出卷须支持**跨主机全局 flock、POSIX 字节锁、原子替换和 fsync**。不要用本地锁模式、对象存储挂载或易失的输出盘。

在仓库根目录替换这两条示例路径。模型和批次目录彼此独立且在仓库外。在准备机或第一台节点执行即可。

```bash
set -euo pipefail
umask 077
export MODELS=/absolute/shared/model-store
export RUNS=/absolute/shared/run-store
export NODES=25
export G09_MODE=joint
mkdir -p "$RUNS"
bash g10/run.sh test
bash g10/run.sh plan
```

两组测试都应为 OK。plan 显示两套权重的锁定版本。复用已有缓存。仅缺失权重时，准备机联网，将 MODELS 指向全新路径，用 `bash g10/run.sh fetch` 下载。数据已就绪，不用再取包。以下均离线执行。

```bash
bash g10/run.sh verify
export G10_OUT="$RUNS/g10-$(date -u +%Y%m%dT%H%M%SZ)"
bash g10/run.sh prepare "$NODES"
```

确认 `G10_PREPARED` 的版本、批号、节点数和模式。NODES 支持 1–25。**日期命令只执行一次**，不要提前创建 G10_OUT。把同一份 MODELS 和 G10_OUT 原值传给所有作业。

### 2　提交一组节点

按当地调度器配置一台机器一个作业。每台仅运行下列命令一次，INDEX 为 0 至 NODES 减 1 的不同整数。每台可见 8 卡，脚本启动四个 4B 和四个 9B 副本，各占一卡。无需再起模型服务或阶段控制器。

```bash
set -euo pipefail
umask 077
: "${MODELS:?}" "${G10_OUT:?}" "${INDEX:?}"
bash g10/run.sh node "$INDEX" >>"$G10_OUT/node-$INDEX.log" 2>&1
```

### 3　直接回传文字

**只取 `$G10_OUT/LATEST.txt` 最后一版。** 正常完成时首行 `state=final`，新联合批为 `g09=done`，已有独立批为 `g09=skip`。内容也会在完成节点的日志中打印。完整转发从 `G10_FLEET` 到 `G10_SHA256` 的全部文本，含其中的 G09 段。可按整行分段，保留原样。另附提交号、实际节点数、起止时间、调度 GPU 小时、故障和重试数，未知填未知。不要发原始日志、文字轨迹、路径、私有库、标签或 ZIP。

**无需 collect。** 个别节点先退出时以总报为准。中断或仅有 running / partial 时按[恢复说明](docs/SYNC.md)处理，不需要在个人电脑上分析。

[联合设计与成本](g10/DESIGN.md) · [G09 分支](g09/DESIGN.md) · [受控工作流](g10/WORLDS.md) · [Scientist](g10/SCIENCE.md) · [原生指标](g10/HA.md) · [匿名报告读法](g10/REPORT.md) · [版本状态](coordination/STATUS.md)
