# VerifierScientist · G08

## 给计算端 Agent 的本次任务

请用这份新快照完成 **一次 G08 离线冻结推理**，结束后仅回匿名文字。资源允许时并行申请 25 台各 8 张 H200，共 200 卡。按实际资源可改为 1 至 25 台，例如沿用上批的 10 台。所有节点共享一个新目录，统一领任务，自动完成有依据的后续实验。无需等中途回复。

本批检验两个问题。把“什么时候不必另核”说清，团队能否保住交付并减少违规？让 Scientist 根据执行结果自己写指令、再按失败修订，比直接选择或从头重写多解决了什么？另有金融与日常生活原生开发任务，单独看业务与风险。

**没有十小时自动暂停，也不会因为预计超时跳过后续。** 参考 G07 实测，全分支最多 71,898 条记录，粗估 640–720 GPU 小时。200 卡约 3–4 小时，80 卡约 8–9 小时，另留启动、阶段等待和回收余量。条件不触发、指令重复或无效均会少跑。按平台允许的充足时长申请，平台硬时限另计。不要添加定时退出。

### 1　准备一次

用原仓库最新 G08 的完整、干净快照，记录 Git 提交号或快照来源。所有节点固定同一版。不要在运行中拉取，不操作旧目录、旧作业。此前若已启动同一批 G08，先核状态，勿重复提交。

沿用 G07 环境。Linux、Bash、Python 3.11、PyTorch 2.11.0、SGLang 0.5.12、Transformers 5.6.0、PyYAML 6、pydantic 2。模型和输出各在仓库外的独立目录。所有节点用相同账号访问同一个持久 POSIX 共享目录，要求支持同目录硬链接、原子创建和时钟同步，本机私有临时目录可写。已有两域 Train–R 开发数据随库提供，无需另发数据包。不要打开留出包。

在仓库根执行，先把示例路径替换为实际绝对路径。若平台可给 10 台，把 NODES 改为 10。准备和汇总都用 CPU。

```bash
set -euo pipefail
umask 077
export MODELS=/absolute/shared/model-store
export RUNS=/absolute/shared/run-store
export NODES=25
mkdir -p "$RUNS"
bash g08/run.sh test
bash g08/run.sh plan
```

三套测试均需 OK。P7_TEST 的 80 个脚本会话来自兼容检查。只用锁定的 Qwen3.5-4B 和 9B，共约 28.7 GB。复用此前缓存。确实缺权重时仅在联网准备机上指定全新 MODELS 目录运行 `bash g08/run.sh fetch`，之后重新校验。无需模型 API，不训练。

```bash
bash g08/run.sh verify
export G08_OUT="$RUNS/g08-$(date -u +%Y%m%dT%H%M%SZ)"
bash g08/run.sh prepare "$NODES"
```

看到 G08_PREPARED 后保存版本、NODES 和 G08_OUT。**日期命令只执行一次**，把相同的 MODELS 和 G08_OUT 原值传给每台节点。不要预建 G08_OUT。

### 2　一次提交全部节点

用当地调度器，每台独占 8 张卡，每台运行一次脚本，INDEX 是从 0 到 NODES 减 1 的唯一整数。每台加载四个 4B 和四个 9B 本地副本。不要在同一机器循环启动多个编号。

```bash
set -euo pipefail
umask 077
: "${MODELS:?}" "${G08_OUT:?}" "${INDEX:?}"
bash g08/run.sh node "$INDEX" >"$G08_OUT/node-$INDEX.log" 2>&1
```

程序自动处理规则提案、挑战、修订、跨工作流复测、改述和原生追加。可用 `bash g08/run.sh status` 查看本批。请勿自行跳阶段或单独执行旧入口。

### 3　并行做一次 G07 只读补查

仅当上批 full 已结束且能读旧目录时，从本次新代码运行下面的 CPU 命令。P7_OUT 指向旧批含 config 和 end 的根。若还保有独立的旧代码快照，可按[补查说明](g08/PREVIOUS.md)加 P7_CODE。旧目录不可用就记 PREV_SKIP unavailable，不影响 G08，不重跑 G07。

```bash
P7_OUT=/absolute/shared/old-run/p7-example bash g08/run.sh previous
```

### 4　全部节点退出后回传

在原 G08 快照和相同 G08_OUT 下执行。看到 G08_STOP exhausted 再汇总。异常、缺回执或其他情况按[故障说明](docs/SYNC.md)处理。

```bash
set -euo pipefail
bash g08/run.sh status
bash g08/run.sh collect | bash g08/run.sh check
bash g08/run.sh brief < "$G08_OUT/G08_REPORT.txt"
```

- 首选回传 G08_CHECKED 行和 `G08_REPORT.txt` 从 G08_BEGIN 至 G08_END 的完整原文，可按行分多条。只容一小段时，优先原样传最后命令的 G08_BRIEF 至 G08_END，完整报告在本机保留。不要重新制表或四舍五入。
- 另附上批 PREV_BEGIN 至 PREV_END 或 PREV_SKIP、代码版本、实际节点数、墙钟、调度 GPU 小时、失败与重试次数。未知写未知。不要混进校验段。
- 只通过原渠道回匿名文字。不推送、不发 ZIP、路径、日志、题目、标签、模型输出或轨迹。保留本地快照和回执。

[实验与分支条件](g08/DESIGN.md) · [提案者](g08/SCIENTIST.md) · [指标与回传格式](g08/REPORT.md) · [交接](coordination/HANDOFF.md) · [状态](coordination/STATUS.md)
