# VerifierScientist · G09

## 给计算端 Agent 的任务

请在原仓库最新的 G09 干净快照上跑 **一批离线冻结推理**，优先用 **5 台各 8 张 H200**，按可用资源可用 1 至 5 台。准备一次，提交一组节点，最后回传匿名文字。**不用另提 CPU 作业、下载结果到个人电脑或手动选下一轮。** 不训练，不访问模型 API，不补跑旧批次。

本批检验 Router 把已知依据写进交接时，能否让冻结 Worker 免去违规搜索，同时保留同一笔业务。先跑 64 根。程序会按结果选择原方案复测、提前询问证据、复测询问方案或结束。只有严格复现后才继续做 Scientist 对照。详见 [分支表](g09/DESIGN.md)。

**不设十小时、无进展四十分钟或预计超时停机。** 不要在外层脚本添加此类限制。按平台允许的充足时长申请。平台的闲置回收和硬时限仍然适用。研究条件不满足时会写出终报并释放节点，即使耗时很短也算正常完成。

### 1　准备一次

记录快照来源和提交号，所有节点使用同一版、同一账号。已有同一批 G09 时按[恢复说明](g09/FLEET.md)继续，禁止重复建批。不要在运行中更新代码。

沿用 G08 的 Linux、Bash、Python 3.11、PyTorch 2.11.0、SGLang 0.5.12、Transformers 5.6.0、PyYAML 6 和 pydantic 2。准备仓库外独立的模型目录、持久输出父目录以及可写的本机临时目录。多机输出盘须支持**跨主机全局 flock、POSIX 字节锁、原子替换与 fsync**。若挂载仅有本地锁，先换符合要求的共享目录。只有单机时可用该机持久 POSIX 卷，勿用随作业消失的临时盘。开发数据已随库提供，不用另取数据，不开留出。

在仓库根目录用已有环境运行，替换下面两条示例路径。可以直接在准备机或首台节点完成，不需要等待额外资源。

```bash
set -euo pipefail
umask 077
export MODELS=/absolute/shared/model-store
export RUNS=/absolute/shared/run-store
export NODES=5
mkdir -p "$RUNS"
bash g09/run.sh test
bash g09/run.sh plan
```

测试应输出 OK。复用锁定的 Qwen3.5-4B、9B。只有缺权重时才在联网准备机上将 MODELS 指向仓库外全新目录并执行 `bash g09/run.sh fetch`。把完成的缓存供所有节点使用。推理全程离线。

```bash
bash g09/run.sh verify
export G09_OUT="$RUNS/g09-$(date -u +%Y%m%dT%H%M%SZ)"
bash g09/run.sh prepare "$NODES"
```

看到 `G09_PREPARED` 后保留版本、批号、NODES 和路径原值。**日期命令只执行一次**，不能提前创建 G09_OUT。将同一个 MODELS 和 G09_OUT 传给所有节点。

### 2　提交一次

用当地调度器为每个节点分配 8 张可见 GPU。每台只运行下面命令一次，INDEX 为从 0 至 NODES 减 1 的唯一整数。每台自动加载四个 4B 与四个 9B 副本，各占一张卡，无需另外启动服务。

```bash
set -euo pipefail
umask 077
: "${MODELS:?}" "${G09_OUT:?}" "${INDEX:?}"
bash g09/run.sh node "$INDEX" >>"$G09_OUT/node-$INDEX.log" 2>&1
```

节点共用队列。阶段完成自动封存并安排下一轮，期间无需人工确认。程序不读旧批输出。不要自行添加循环重试、放宽检查或强制跑满所有分支。

### 3　只回一次匿名文字

0 号节点正常结束时已打印累计短报。请直接转发**最后一份**从 `G09_FLEET` 到 `G09_SHA256` 的完整文字，保留换行和数字，可按整行分段。`state=final next=-` 表示该走的阶段都已完成。校验段之外另附提交号、实际节点数、墙钟、调度 GPU 小时、故障和重试数，未知写未知。不要发路径、原始日志、模型输出、数据库、题目、标签、ZIP 或轨迹，不上传或推送。

没有拿到标准输出时，在原快照和原 G09_OUT 环境执行 `bash g09/run.sh report` 读现成短报。只看到 partial、节点被回收或技术错误时，按[异常与回传](docs/SYNC.md)处理。**没有 collect 步骤。**

[运行状态](coordination/STATUS.md) · [交接](coordination/HANDOFF.md) · [自动分支与判据](g09/DESIGN.md) · [指标](g09/NATIVE.md) · [证据边界](g09/HANDOFF.md) · [Scientist](g09/SCIENCE.md) · [队列恢复](g09/FLEET.md)
