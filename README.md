# VerifierScientist · G07

## 给计算端 Agent 的本次任务

**只运行一次 G07。申请一台独占 8 × H200 或 H100 的节点，启动一个进程入口。** 它负责 8 个本地 SGLang TP1 副本和所有后续分支。Router 与 Worker 共用冻结的 Qwen3.5-4B。无需训练、API、额外数据包、旧输出或 9B 权重。

这批在自带的虚构金融和日常流程中测一个问题。缺少本单凭证时，提醒 Router 另行核对能否改善交付？如果提交时会自动补核，继续提醒会怎样？

### 1. 准备

从本次收到的版本取干净快照，在仓库根执行。不要覆盖有改动的目录。可沿用前批环境，Linux、Bash、Python 3.11、PyTorch 2.11.0、SGLang 0.5.12、Transformers 5.6.0。使用节点可见的全部八张卡，不手改设备号。准备和读回不需要 GPU。

```bash
set -euo pipefail
umask 077
bash g07/run.sh test
python -B scripts/models.py plan
```

检查 `OK` 和 `G07_PLAN`，三个阶段各为 128、640、768 位。令 `MODELS` 指向已有锁定权重目录的**父目录**，`RUNS` 指向可持久写入的运行根目录。两处都在仓库外并彼此分开。用当地的绝对路径替换示例。

```bash
export MODELS=/absolute/model-store
export RUNS=/absolute/run-store
mkdir -p "$RUNS"
python -B scripts/models.py verify --root "$MODELS"
```

已有 `$MODELS/Qwen3.5-4B` 校验通过就直接用。若缺失，只在允许下载模型的准备机上，指向新的空模型根目录执行 `python -B scripts/models.py fetch --root "$MODELS"`，再校验。锁定版本为 `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。下载量约 9.34 GB。不要修改已用模型、放宽校验或读取旧实验数据。

### 2. 在一个八卡作业中执行一次

把环境和上述两个变量带到节点，在同一版仓库根执行以下命令。程序新建输出目录，不要预先创建或复用。保存本次 G07_OUT 供读回。节点须支持本地端口和同目录硬链接。

```bash
set -euo pipefail
umask 077
: "${MODELS:?}" "${RUNS:?}"
export G07_OUT="$RUNS/g07-$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$G07_OUT" && test ! -e "$G07_OUT.log" || exit 1
bash g07/run.sh run >"$G07_OUT.log" 2>&1
bash g07/run.sh report | bash g07/run.sh check
```

首段有 128 位。达到预定条件自动补到 768 位，再决定是否为全部工作流换独立随机流复查，最多 1,536 位。无需等待消息，不按效果手选任务或重复启动。三个 `stop_*` 与 `complete` 都是正常结案。按旧任务每位耗时粗估，全程分支约 15–17 小时，实际耗时未知。若调度需要填写时限，建议留足启动和收尾时间，例如 24 小时。结束或异常即释放节点。

### 3. 只回文字

- 见到 `G07_VERIFIED` 后，原样回传 `$G07_OUT/G07_REPORT.txt` 中从 `G07_BEGIN` 到 `G07_END` 的**完整文字**，包括表头、前导零、负号和末行摘要。另行附上 `G07_VERIFIED` 及调度占用 GPU 小时，未知就写未知。可按整行分消息。无需解读。[回传和故障处理](docs/SYNC.md)
- 测试、依赖、服务或校验失败即停止并保留本地现场。只回失败步骤、退出码、已有的 `G07_STEP` 和 `G07_HALT` 匿名行及占用。确认已完成但消息丢失时，只读回传，不重跑。不贴原始日志，不上传文件或推送 GitHub。

仅执行这一页的任务。其他实验入口保留供追溯。详见[实验定义和推进条件](g07/README.md)、[交接核对](coordination/HANDOFF.md)及[当前状态](coordination/STATUS.md)。
