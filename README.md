# VerifierScientist · G07 并行批次

## 给计算端 Agent 的本次任务

**请一次安排 25 台八卡 H200，共 200 卡，目标约 10 小时。** 同一份代码、模型、共享运行目录。每台一个作业入口，全部节点动态领任务。两档模型均冻结，推理离线，不训练，不接外部 API。只通过原渠道回匿名文字，不上传文件。

先确认此前是否已经安排旧版 `643f034` 的单节点 G07。二选一即可，禁止两种模式都启动。

| 情况 | 本次 MODE | 新节点和编号 |
|---|---|---|
| 旧版尚未安排 | `full`，已包含原 G07 | 25 台，0 至 24 |
| 旧版已安排、正在执行或已完成 | `side`，跳过整条旧版受控 4B/4B 线 | 24 台，0 至 23。旧版独立保留，按原版回传 |

不要修改旧快照、旧作业或输出目录。用本次链接指向的完整、干净新快照。没有单独数据包，所需两域开发源已在仓库。不要打开留出包。此前的单机入口和其他历史命令都不用于本次新批次。

### 1. 准备机执行一次

在仓库根目录沿用前批环境。Linux、Bash、Python 3.11、PyTorch 2.11.0、SGLang 0.5.12、Transformers 5.6.0、PyYAML 6、pydantic 2。各节点可读同一模型根，输出放同一持久共享 POSIX 文件系统，例如 FSx for Lustre，需支持同目录硬链接。两处都在仓库外，彼此独立。作业须使用可互读写的同一账号和一致的时钟。各节点另有本机可写的私有临时目录。

```bash
set -euo pipefail
umask 077
export MODELS=/absolute/shared/model-store
export RUNS=/absolute/shared/run-store
export MODE=full
mkdir -p "$RUNS"
bash parallel7/run.sh test
bash parallel7/run.sh plan
```

用当地绝对路径替换示例，若旧版已安排则设置 `MODE=side`。检查两组测试均为 OK，P7_TEST 显示 80 个原生脚本会话。只需 Qwen3.5-4B 与 Qwen3.5-9B，锁定版本见 plan，约 28.7 GB。已有 G03 至 G06 权重直接校验。缺失时仅在允许下载的准备机向新空目录执行 `bash parallel7/run.sh fetch`。不覆盖旧权重，不更换版本。

```bash
bash parallel7/run.sh verify
export P7_OUT="$RUNS/p7-$(date -u +%Y%m%dT%H%M%SZ)"
bash parallel7/run.sh prepare "$MODE"
```

等 `P7_PREPARED`，记下输出的版本、模式、节点数。保存这次生成的 P7_OUT 值。**只在准备机生成一次，所有节点继承相同绝对路径**，不要各自重新运行日期命令。准备、汇总不需要 GPU。

### 2. 并行提交全部节点

用当地调度器一次提交上述数量的独占八卡作业。每台运行以下内容一次。环境变量 MODELS、P7_OUT 与准备阶段相同，INDEX 是该节点的唯一整数编号。每台分配 8 张卡，建议申请 12 小时以留出启动和收尾。无需等待中途反馈，不要在单机循环执行多个编号。

```bash
set -euo pipefail
umask 077
: "${MODELS:?}" "${P7_OUT:?}" "${INDEX:?}"
bash parallel7/run.sh node "$INDEX" >"$P7_OUT/node-$INDEX.log" 2>&1
```

每台自动启 4 个 4B 和 4 个 9B 本地副本。先完成原生任务与受控先导，再依据实测差异、自动核验、复查噪声和剩余时间选后续阶段。每个节点会自动领取下一组任务。程序按整轮完成情况决定提前结束，不补跑已完成组，不需要人为选方向。可按需执行 `bash parallel7/run.sh status`，不轮询 GitHub。

### 3. 全部节点退出后，只回文字

在原版本和原 P7_OUT 下执行以下命令，使用 `pipefail`。**只有全部节点已退出才做汇总**。

```bash
set -euo pipefail
bash parallel7/run.sh status
bash parallel7/run.sh collect | bash parallel7/run.sh check
```

出现 `P7_CHECKED` 后，把 `$P7_OUT/P7_REPORT.txt` 的 **P7_BEGIN 至 P7_END 原样完整回传**，可按行分多条。另附 P7_CHECKED 行、调度总 GPU 小时、实际节点数与墙钟。若为 side，原版报告另发，不拼进这段文字。

技术失败时不自动重试、不删除、不补填。已正常运行的节点按程序决定是否继续。仅在出现技术中止时按[故障和部分回传说明](docs/SYNC.md)处理。不贴日志原文、设备标识、私有路径、任务内容或模型输出。

[实验问题和自动分支](parallel7/README.md) · [原生任务范围](parallel7/NATIVE.md) · [规则修订](parallel7/SCIENTIST.md) · [交接核对](coordination/HANDOFF.md) · [当前状态](coordination/STATUS.md)
