# VerifierScientist · 首轮单种子实验

**本批只跑 seed 11。** 金融、日常生活两个方向各自从零步开始。每域先跑固定规则 R，检查通过后自动接 Open、Enhanced、Static，最多 8 条主训练，每条 64 步。只更新 Router 发给已选 Worker 的委派正文。Worker、选人、其他 Router 回合与判定模型权重全部冻结。只做本域来源验证 V，完成即停。

**2,000 GPU 小时是两域和所有节点合计的参考值。** 接近或超过时记录提示，队列继续。本轮无默认卡时硬上限。请遵守执行端实际配额和截止时间，不因剩余预算增加实验。详见[预算与调度](docs/DISPATCH.md)。

接手先读 [执行约定](AGENTS.md)、[当前状态](coordination/STATUS.md)、[交接步骤](coordination/HANDOFF.md)和[实验分支](docs/PROTOCOL.md)。旧版全量启动命令已停用。需在实际 H100/H200 上验证显存、性能和恢复。

## 1　准备机获取代码、数据和模型

```bash
git clone --depth 1 --single-branch --branch main https://github.com/YujunZhou/VerifierScientist.git
cd VerifierScientist
git rev-parse HEAD
(cd bundles && sha256sum -c SHA256SUMS)
```

已有副本时按[手动更新](coordination/HANDOFF.md)操作。核对研究方指定的提交号。两份[公开压缩包](bundles/README.md)随仓库提供，无需附件。初始化只安装来源包，不解包终评材料。将代码、来源包、校验清单和依赖带到计算环境，不需重建 HarnessAudit。

在兼容执行节点的平台上使用独立环境。参考 Linux x86-64、Python 3.11、PyTorch 2.11.0、veRL 0.8.0、SGLang 0.5.12。按实机驱动准备 CUDA 库和内核缓存。示例路径请换为实际绝对路径。

```bash
export WHEELS=/private/wheels MODEL_ROOT=/private/models
python3 -m pip wheel -r requirements.txt --wheel-dir "$WHEELS"
python3 -m pip install 'huggingface-hub==1.27.0'
python3 scripts/models.py fetch --root "$MODEL_ROOT"
python3 scripts/models.py verify --root "$MODEL_ROOT"
```

只下载原版未量化 Qwen3.5-4B。权重和环境存放在仓库外，详见[输入准备](docs/PREPARATION.md)。计算端仅使用本地 GPU、回环服务与必需共享存储，禁止外部模型 API。

## 2　离线自检

```bash
umask 077
export WHEELS=/private/wheels
python3 -m pip install --no-index --find-links "$WHEELS" -r requirements.txt
python3 -m pip check
RUN="$(mktemp -d)/check" bash run.sh check
```

自检在临时目录测试来源包、单种子分支、预算计量、报告和 veRL 接口，再运行合成示例。默认跳过两项需要外部原版目录的检查。自检不会训练真实模型，模拟结果不能作为论文证据。

## 3　一个批次只初始化一次

确认无已有批次。所有节点共享同一个绝对路径 `RUN`。先做[跨机锁检查](docs/DISPATCH.md)。在仓库外选一个尚不存在的私有目录。下例并发上限为两组，按实际资源调整，第一步只启动一组预检。

```bash
umask 077
export MODEL=/private/models/Qwen3.5-4B RUN=/private/runs/vs-screen-11
export SCOPE=screen SCREEN_SEED=11 SCREEN_ARMS=R,Open,Enhanced,Static
export MAX_STEPS=64 P_BUDGET=1024 GPUS_PER_JOB=8 ACTOR_GPUS=4 MAX_JOBS=2
unset SOURCES HOLDOUT ALTERNATE
export BUNDLED_HOLDOUT=0
# 检查是否继承了旧配置。只有执行端明确要求的硬限制才保留。
printf 'GPU_HOURS=%s DEADLINE=%s\n' "${GPU_HOURS-}" "${DEADLINE-}"
```

旧终端如残留无效的 `GPU_HOURS` 或 `DEADLINE`，先清除相应变量。**不要把 2000 填进 GPU_HOURS。** 该可选变量是任务卡时硬上限。执行端有硬截止时按 Unix 秒设置 `DEADLINE`，另由调度器约束实际账单。

```bash
bash run.sh init
bash run.sh status
```

核对 `campaign.json` 中的 `screen_seed=11`、四种方法、`final=false`、`reserve=false`，以及状态里的 `limits`。已有 RUN 禁止再次初始化。

## 4　执行和收尾

每台实际分配的机器在同一版本目录启动一次，使用调度器给出的数字设备编号。每组默认同节点 8 卡，前 4 卡运行 veRL、Ray、FSDP2 和原生 GRPO，后 4 卡承担冻结推理。先一组，确认预检、实际吞吐和存储后再扩组。不要逐卡启动。

```bash
export RUN=/private/runs/vs-screen-11
: "${CUDA_VISIBLE_DEVICES:?}"
bash run.sh start
```

没有新消息时继续执行本批允许的任务。用 `bash run.sh status` 查看进度，`pause` 和 `resume` 可暂停与恢复。所有领取进程退出后汇总并检查。

```bash
bash run.sh status
bash run.sh report
python3 -m vs.audit --root "$RUN"
```

查看 `$RUN/BUDGET.md`、`$RUN/outbox/PILOT.md`、`DECISIONS.md`、`INDEX.md` 和 `summary.json`。`release` 只表示本次可运行方向的来源结果已齐。先确认两域各自的停止原因和失败项。报告检查只验证文件一致性。所有结果仅留执行端，不上传 GitHub，不轮询远端，不自动补种子。

[模型和训练](docs/MODEL.md) · [规则发现](docs/SCIENTIST.md) · [结果解释](docs/ANALYSIS.md) · [本地记录](docs/SYNC.md) · [四轮历史参考](results/README.md)
