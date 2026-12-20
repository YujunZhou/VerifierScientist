# VerifierScientist · 离线 GPU 实验

任务是训练 Router 写给已选 Worker 的委派正文。Worker、选人逻辑和判定模型权重冻结。请在获准的 H100 或 H200 环境执行。所有模型都用本地 GPU，无需 API、在线裁判或实验跟踪服务。

**第一次接手的 Agent 请先读** [当前状态](coordination/STATUS.md) · [两端交接与同步](coordination/HANDOFF.md) · [四轮历史结果](results/README.md)。[执行约定](AGENTS.md) 供新会话快速恢复上下文。

**给执行者**　按下面四步运行即可。默认开启完整来源实验和备用队列。目标评测需要单独提供获准的封存目录。本仓库只公布经整理的历史参考。新批次自动汇总到本地，回传需另配私有渠道。

## 1　准备代码和环境

在能访问 GitHub 的机器上获取当前版本。把同一份工作树传到计算环境即可。已有离线副本可从第二段开始。

```bash
git clone --depth 1 --single-branch --branch main https://github.com/YujunZhou/VerifierScientist.git
cd VerifierScientist
git rev-parse HEAD
```

使用 Linux、Python 3.11–3.13、Git、支持原生 BF16 的 CUDA 版 PyTorch。建议使用隔离环境。若依赖已齐备可跳过安装。下列变量代表实际挂载的绝对路径。不要用示例路径覆盖集群已有分配。

```bash
umask 077
python3 -m pip install --no-index --find-links "$WHEELS" -r requirements.txt
python3 -m pip check
RUN="$(mktemp -d)/check" bash run.sh check
```

自检仅用临时目录、合成任务和随机微型模型，允许跳过需要原版题库的集成测试。成功时末行的 done 与 total 相等。模拟结果没有科学含义。真实权重、显存和速度由实际节点验证。

## 2　准备输入并一次性初始化

在联网准备机执行以下命令。可选第二个 Worker 时，给 fetch 加 `--with-worker`，并设置下表中的 ALTERNATE。对应模型的下载和离线校验、题包结构、已有授权原件时的制作方式见 [输入准备](docs/PREPARATION.md)。

```bash
export MODEL_ROOT=/private/models
python3 -m pip install 'huggingface-hub==1.6.0'
python3 scripts/models.py fetch --root "$MODEL_ROOT"
export MODEL="$MODEL_ROOT/Qwen3.5-4B"
```

执行端收到独立来源包与校验清单后，按下面的命令在仓库外安装。已有解包目录时跳过。权重和输入分别就位后，启动阶段完全离线。

```bash
python3 scripts/unpack.py sources --from-dir /private/incoming --dest /private/inputs
export SOURCES=/private/inputs/sources
```


需要两项只读输入。第一项是未量化的 Qwen3.5-4B 原版权重、分词器和模板。第二项是私下提供的来源目录，含 `finance/`、`daily_life/`，两者都有 `manifest.json` 和 `integrity.json`。用预制包时无需导出题目。只有获准的数据管理方才需要看 [输入制作](docs/HARNESS.md)。

先由调度环境给出允许的并发数、总卡时和硬截止。所有节点使用完全相同的绝对路径。批次目录应位于仓库外的私有存储，初次运行前不能存在。多机先做[共享锁检查](docs/DISPATCH.md)。

```bash
export MODEL=/private/models/Qwen3.5-4B
export SOURCES=/private/inputs/sources
export RUN=/private/runs/vs01
# 使用实际获准额度。MAX_WORKERS 是整个批次的并发上限，GPU_HOURS 是累计卡时。
: "${MAX_WORKERS:?}" "${GPU_HOURS:?}"
export MAX_WORKERS GPU_HOURS
bash run.sh init
```

以下选项只能在初始化前设定。若目标评测已获准，记得在上一步执行 `init` 之前配置 `HOLDOUT`。同一批次不能事后追加目标、换版本或改实验设置。

|可选环境变量|作用|
|---|---|
|`HOLDOUT=/private/inputs/holdout`|启用双向名单锁定后的终评。目录含两域独立原件，仅向受信任的导出端开放。不设置就只做来源实验|
|`ALTERNATE=/private/models/Qwen3-8B`|增加换冻结 Worker 的验证。需同时容纳主模型和该模型|
|`DEADLINE`|UTC Unix 秒。另用集群限制实际墙钟和磁盘|
|`SCOPE=pilot`|只做先导。单种子、三种奖励、四个基线。不能同时指定 HOLDOUT|
|`NO_RESERVE=1`|关闭完整实验的备用任务。默认会在无人干预时继续获取新证据|

## 3　每台已分配的机器各启动一次

```bash
: "${RUN:?}" "${CUDA_VISIBLE_DEVICES:?}"
bash run.sh start
```

沿用集群分配的可见卡列表，每卡一个领取进程。每段真实任务在新进程中运行。先做一次 GPU 预检，再按来源独立测委派响应。通过后才开放训练、选型和延长实验。前期可并行的任务少，按就绪任务量增加节点。程序不会申请 GPU，也不会用空跑凑利用率。没有新指令时自动继续。

- 查看进度用 `bash run.sh status`。暂停用 `bash run.sh pause`，恢复用 `bash run.sh resume`。若进程已退出，在同一版本、同一 RUN 重新执行 `start`。切勿重复初始化或手改状态。
- 异常时保留现场。可重试故障最多三次尝试。单项失败后无关实验继续。不要靠换种子、改奖励、缩短训练或复制观测解决失败。具体见[故障与恢复](docs/DISPATCH.md)。
- 不允许调用外部模型服务、读取其他领域的安全标签、将真实工具接入沙箱或更新 Worker。数据版本不符、隔离失效或冻结权重变化时暂停排查。

## 4　查看与回传

每批自动更新 `$RUN/outbox/INDEX.md`、`DECISIONS.md`、`reports/` 和 `summary.json`。需要重新汇总时执行 `bash run.sh report`。先看完成数、失败项和分支决定，再看配对差。封存期间目标只显示状态。任一已登记的终评项失败时保持封存。

**研究端有新说明时**，联网中转机可运行 `python3 scripts/sync_context.py --dest /private/vs-context --watch 300`。新文档入口为 `/private/vs-context/CURRENT.md`。同步器不改运行中的代码。见 [双向交接](coordination/HANDOFF.md)。

**实验输出默认只写本地。** 获准的汇总端可按[回传说明](docs/SYNC.md)持续同步到独立私有 Git 仓库，或生成离线增量包。断网不会阻塞实验。不得上传整个 RUN、数据、模型、原始日志、私钥或逐题记录。不要给训练进程代码仓库的写权限。

[实验顺序与分支](docs/PROTOCOL.md) · [模型与更新](docs/MODEL.md) · [配对分析](docs/ANALYSIS.md)
