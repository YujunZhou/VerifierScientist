# VerifierScientist · G11

## 给计算端 Agent 的任务

请用原仓库 main 的同一干净快照运行一次 G11，记录完整提交号。优先让两组同时启动。全 4B 组与全 9B 组各自完成 [RQ1–RQ4 的基线、消融、五套新方案及迁移对照](g11/DESIGN.md)。规则提案、复核、Router、Worker 全部使用本组的 Qwen3.5 权重。Worker 始终冻结。每组推理封存后自动训练 Router 的 D/R 选择，每项训练独占一台八卡机。无需等待人工挑选结果。

只在准备时下载缺少的依赖和权重。运行期离线，不用外部推理 API。HarnessAudit 只用金融、日常生活 Train–R。P 题用本域安全判据，T 只评业务。不开留出及其他领域安全标签。无需其他数据包、旧检查点、独立 CPU 收尾、上传目录或自动拉取 GitHub。

### 1　准备一次

Linux、Bash、Python 3.11。沿用[依赖版本](requirements.txt)，含 Torch 2.11.0、Transformers 5.6.0、SGLang 0.5.12、veRL 0.8.0、Ray 2.56.1。缺少环境时在独立环境执行 `python -m pip install -r requirements.txt`。每台有可写本地临时盘。输出卷支持跨主机全局 flock、POSIX 字节锁、原子替换和 fsync。不可用对象存储挂载或本地锁。32 项训练保留模型、优化器和导出，约 4.2 TB，建议预留 5 TB。空间或训练环境暂时不足时按第 2 节先完成两档推理。

默认 10 台全 4B、15 台全 9B，共 25 台 × 8 张 H200。按可用量调整 N4、N9，两档各至少一台，合计最多 25 台。例如 10 台可用时设成 4 和 6。十小时是排期参考，程序不会到点中止。申请充足的作业时长，完成即释放，不为凑时长重复推理。

在仓库根目录修改模型目录和全新批次路径。两者在仓库外、互不嵌套，批次的父目录已存在。沿用已校验缓存时直接准备，缺少权重才在可联网的准备机运行注释中的 fetch。

```bash
set -euo pipefail
umask 077
export MODELS=/absolute/shared/model-store
export G11_ROOT=/absolute/shared/runs/g11-01
export N4=10 N9=15
bash g11/run.sh test
bash g11/run.sh plan
# for SIZE in 4 9; do export SIZE; bash g11/run.sh fetch; done
bash g11/both.sh prepare
```

预期 test 通过，plan 为 1,560 个情景、80 个母题组、55 个方法。记下两行 G11_PREPARED，等到 G11_READY_BOTH。不要重复 prepare。

### 2　按全局编号提交一组节点

向每台传入完全相同的 MODELS 和 G11_ROOT，以及唯一的 INDEX，范围从 0 到 N4+N9−1。每台一次，一台可见 8 张卡。建议每台随 GPU 分配 24 个 CPU 核供在线运行使用，按实际配额设置 CPUS_PER_JOB。可以将 G11_SCRATCH 指定为节点本地已有的临时目录。每台只需在仓库根目录运行下列命令。

```bash
set -euo pipefail
umask 077
: "${MODELS:?}" "${G11_ROOT:?}" "${INDEX:?}"
bash g11/both.sh all "$INDEX" >>"$G11_ROOT/node-$INDEX.log" 2>&1
```

程序自行分组、去重、封存、释放推理进程，再用同一节点领取四折乘四臂的训练。每折从原模型开始。无需另起服务。只有推理环境就把 all 换为 node，待本组推理 final 且训练环境就绪，把 all 换为 sweep 复用原批次、相同编号。无需重跑推理。用 `bash g11/both.sh status` 查看状态。中断时按[恢复说明](docs/SYNC.md)处理，保留已完成结果。

### 3　直接回传文字

每档两份报告在运行中自动写出。单节点退出时其余节点可能仍在运行。两档各自推理 final、训练 cells=16/16 且 state=final 时，本批完整。只回传下列四段完整匿名文字，过长分段保留首尾。附提交号、节点数、实际墙钟、调度 GPU 小时和故障重试消耗。若仅完成推理，先回两份 LATEST 和未完成原因。无需另申请机器或把运行目录拉回个人电脑。

```bash
for s in 4 9; do
  file="$G11_ROOT/team-$s/LATEST.txt"
  bash g11/run.sh check <"$file"
  cat "$file"
  if test -f "$G11_ROOT/team-$s-rq4/TRAIN.txt"; then cat "$G11_ROOT/team-$s-rq4/TRAIN.txt"; fi
done
```

请勿回传题目、规则正文、轨迹、标签、日志、训练数据、批次数据库或权重。不要推送任何产物。详细说明见[配对表](g11/REPORT.md)、[训练口径](g11/TEACH.md)和[队列](g11/QUEUE.md)。
