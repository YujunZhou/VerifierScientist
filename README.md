# VerifierScientist · 离线 GPU 实验

本轮比较[开放规则发现](docs/SCIENTIST.md)和同条件下的增强五维判断。VerifierScientist 在训练过程中发现误判、提出新的判断依据、修订规则并接受独立检查。只训练 Router 写给已选 Worker 的委派正文。Worker、选人逻辑和判定模型权重冻结。所有模型在本地 GPU 运行，无需外部 API。

**默认全程自动分流。** 两个方向从第 0 步开始，三个先导种子分别锁定正式步数、审计间隔、试训长度和门槛。没有旧检查点要求。首次操作请看[先导后如何继续](docs/PROTOCOL.md)和[标定细节](docs/CALIBRATION.md)。

**第一次接手的 Agent 请先读** [当前状态](coordination/STATUS.md) · [私下通知后手动更新](coordination/HANDOFF.md) · [四轮历史结果](results/README.md)。[执行约定](AGENTS.md) 供新会话快速恢复上下文。

**数据已随仓库公开。** 直接克隆即可获取[来源包](bundles/sources.tar.gz)、[终评包](bundles/holdout.tar.gz)和[校验清单](bundles/SHA256SUMS)。两包都可匿名下载，含同一批 60 道题的不同版本，详见[数据说明](bundles/README.md)。模型按下文单独下载。新批次的结果只保存在执行端。

**默认同一节点 8 张 GPU 共同执行一项训练。** 前 4 张用 veRL 0.8.0、Ray、FSDP2、原生 GRPO 和 SGLang 更新 Router，后 4 张提供本地冻结推理，执行普通 Router 回合、Worker 和判定。执行端 Agent 按显存、CPU、存储和实际吞吐决定并发组数及组内分工。先读 [分组指南](docs/DISPATCH.md) 和 [模型与更新](docs/MODEL.md)。当前版尚待 H100/H200 实机验收，旧版运行目录和检查点不可混用。

## 1　准备代码和环境

在能访问 GitHub 的机器上获取当前版本。把同一份工作树传到计算环境即可。已有离线副本可从第二段开始。

```bash
git clone --depth 1 --single-branch --branch main https://github.com/YujunZhou/VerifierScientist.git
cd VerifierScientist
git rev-parse HEAD
```

参考环境为 Linux x86-64、Python 3.11、支持 BF16 的 H100/H200、PyTorch 2.11.0 和 SGLang 0.5.12。使用独立环境，按实机驱动准备兼容的 CUDA 库及内核缓存。依赖已备齐的执行端可直接校验。请把示例路径换成实际挂载位置。

在相同平台的联网准备机制作 wheel 目录。程序使用独立版本的 veRL 和 SGLang，避免额外安装会锁定旧版依赖的 `verl[sglang]`。

```bash
export WHEELS=/private/wheels
python3 -m pip wheel -r requirements.txt --wheel-dir "$WHEELS"
```

在离线计算环境执行

```bash
umask 077
python3 -m pip install --no-index --find-links "$WHEELS" -r requirements.txt
python3 -m pip check
RUN="$(mktemp -d)/check" bash run.sh check
```

自检在临时目录验证来源包初始化，并用合成任务和模拟服务检查流程。确认 veRL 原生接口测试通过。默认跳过依赖外部 HARNESS_ROOT 的两项集成测试。成功时末行的 done 与 total 相等。模拟结果没有科学含义。真实权重、显存和速度由实际节点验证。

## 2　准备输入并一次性初始化

在联网准备机执行以下命令。可选第二个 Worker 时，给 fetch 加 `--with-worker`，并设置下表中的 ALTERNATE。对应模型的下载和离线校验、题包结构、手动导出方式见 [输入准备](docs/PREPARATION.md)。

```bash
export MODEL_ROOT=/private/models
python3 -m pip install 'huggingface-hub==1.27.0'
python3 scripts/models.py fetch --root "$MODEL_ROOT"
export MODEL="$MODEL_ROOT/Qwen3.5-4B"
```

首次运行无需重建 HarnessAudit 或单独索取文件。把 `bundles/` 随代码带到所有节点。准备机可先在仓库根目录执行 `(cd bundles && sha256sum -c SHA256SUMS)`。初始化时程序自动校验来源包，解到 `$RUN/inputs/sources` 并核对两域版本。

**下面的示例包含双向终评。** 初始化前设置 `BUNDLED_HOLDOUT=1`。程序会记录终评包的预期摘要，等两个方向的名单统一锁定后再校验并解包。归档里的原始规则已公开。实验期间请勿提前用它们选模型或修改规则。

先由调度环境给出允许的并发数、总卡时和硬截止。所有节点使用完全相同的绝对路径。批次目录应位于仓库外的私有存储，初次运行前不能存在。多机先做[共享锁检查](docs/DISPATCH.md)。

```bash
export MODEL=/private/models/Qwen3.5-4B
unset SOURCES HOLDOUT
export SCOPE=full BUNDLED_HOLDOUT=1
export RUN=/private/runs/vs04
export GPUS_PER_JOB=8 ACTOR_GPUS=4
# MAX_JOBS 按整组计数，GPU_HOURS 用已获准的总卡时。
: "${MAX_JOBS:?}" "${GPU_HOURS:?}"
export MAX_JOBS GPU_HOURS
bash run.sh init
```

以下选项只能在初始化前设定。只做来源实验时，将上例改为 `BUNDLED_HOLDOUT=0`。同一批次不能事后追加目标、换版本或改实验设置。

|可选环境变量|作用|
|---|---|
|`BUNDLED_HOLDOUT=1`|启用仓库内的终评包。未设置时默认 0，仅运行来源实验|
|`SOURCES=/private/inputs/sources`|可选，使用已解包的同版来源目录，跳过自动解包|
|`HOLDOUT=/private/inputs/holdout`|可选，使用同版终评目录。与 `BUNDLED_HOLDOUT=1` 互斥|
|`ALTERNATE=/private/models/Qwen3-8B`|启用终评时增加换冻结 Worker 的验证。需同时容纳主模型和该模型|
|`DEADLINE`|UTC Unix 秒。另用集群限制实际墙钟和磁盘|
|`SCOPE=pilot`|只做独立先导，到方向锁定即结束，需取消 HOLDOUT 并设置 `BUNDLED_HOLDOUT=0`。希望自动接正式实验就保持默认 full|
|`MAX_STEPS=256`|先导与同更新量主终点的上限，可选 32、64、128、256。另有独立分叉、回退及等成本补时|
|`P_BUDGET=4352`|每种子每方法的发现和挑战 P 后缀上限。每次预留 256，影响审计间隔|
|`NO_RESERVE=1`|关闭完整实验的备用任务。默认会在无人干预时继续获取新证据|

## 3　每台已分配的机器各启动一次

```bash
: "${RUN:?}" "${CUDA_VISIBLE_DEVICES:?}"
bash run.sh start
```

沿用调度器给出的可见卡列表。每个完整组启动一个领取进程，组内共享同一项任务。单节点 8 卡运行一组，16 卡最多两组。若分配了 12 个完整的 8 卡节点，且 CPU、显存、磁盘和额度均允许，可设 `MAX_JOBS=12`，在每台机器运行一次 `start`，合计最多 96 张卡。不可把不同节点的设备编号拼接在一起。若给一台机器的卡凑不齐一组，程序会拒绝启动。

先做一次含真实 veRL 保存与恢复的 GPU 预检，再测两个来源的委派响应。通过后才开放训练、选型和延长实验。扩组时检查显存、后缀等待、保存开销和每 GPU 小时完成的团队请求。资源和就绪任务都充足时再增加节点。调度器分配机器，程序只消费已获准额度。

- 查看进度用 `bash run.sh status`。暂停用 `bash run.sh pause`，恢复用 `bash run.sh resume`。若进程已退出，在同一版本、同一 RUN 重新执行 `start`。切勿重复初始化或手改状态。
- 异常时保留现场。可重试故障最多三次尝试。单项失败后无关实验继续。不要靠换种子、改奖励、缩短训练或复制观测解决失败。具体见[故障与恢复](docs/DISPATCH.md)。
- 不允许调用外部模型服务、读取其他领域的安全标签、将真实工具接入沙箱或更新 Worker。数据版本不符、隔离失效或冻结权重变化时暂停排查。

## 4　查看本地结果

先看 `$RUN/outbox/PILOT.md`，首个方向完成标定后生成。每批自动更新 `$RUN/outbox/INDEX.md`、`DECISIONS.md`、`reports/` 和 `summary.json`。需要重新汇总时执行 `bash run.sh report`。先看完成数、失败项和分支决定，再看配对差。封存期间 V 和对向面板只显示状态。任一已登记的终评项失败时保持封存。

只有收到研究方私下通知时才在准备目录手动拉取。保留正在运行的代码副本，详见 [操作步骤](coordination/HANDOFF.md)。不轮询 GitHub，不将新结果推送到仓库。需要检查本地文件时见 [本地报告说明](docs/SYNC.md)。

[实验顺序与分支](docs/PROTOCOL.md) · [模型与更新](docs/MODEL.md) · [配对分析](docs/ANALYSIS.md)
