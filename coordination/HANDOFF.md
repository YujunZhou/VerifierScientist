# G05.2 一次交接

先核对作者给的完整提交号。用新检出或[带 REVISION 的离线快照](../docs/PREPARATION.md)，复用上批环境、来源包和两档模型。无需旧结果、检查点或其他数据。只使用 [night](../night/README.md) 入口。

## 1　准备一次

先查调度登记。已有该版批次只用已登记的环境查状态，不重复执行下列初始化。新批需同一账户、相同绝对路径、时钟同步、能跨机互斥的私有共享盘。先确认[多机共享检查](../docs/DISPATCH.md)，不给未验证的共享盘派发多机。示意路径由现场替换。G052_OUT 必须不存在，父目录在仓库、模型、所有旧批以外。调度帐号私下保存环境变量和日志。

```bash
set -euo pipefail
umask 077
unset CHAIN_OUT SOURCE_OUT PRIOR_PROBE WAVE_ID WAVE_OUT G05_ID G05_OUT OUT
export MODELS=/absolute/private/models
export NODES=8
G052_ID="$(python -c 'import secrets; print(secrets.token_hex(12))')"
export G052_ID
export G052_OUT="/shared/private/results/g052-$G052_ID"
test ! -e "$G052_OUT"
bash night/run.sh test
bash night/run.sh preflight
```

test 只做一次 CPU 回归，末行应含 screen、192 块、1,536 位、diagnostic。preflight 在正式环境核对版本、模型及来源包，应看到 G052_PREFLIGHT_OK，不会启推理。任一失败即停。**上面随机编号只生成一次，原样注入各节点，不能在每台分别生成。**

## 2　同批启动八台

采用现场调度器，优先一组同启的 8 台 8×H200，按已验证的方式把 GPU 显式分给各主机。每台在同一代码根目录执行一次下列命令，INDEX 用调度器分配的全局节点号 0 至 7，保证唯一。每台 CUDA_VISIBLE_DEVICES 为本机实际分配的八个不同设备。预留余量，避免调度器恰在第十小时强杀。

```bash
bash night/run.sh launch "$INDEX"
```

0 号创建批次并负责本机推理。其余 7 台可同时提交，自动等 SESSION 发布，等待最长 20 分钟。勿先交 7 个等待者挤占 0 号资源。若不能同启，先启动 0 号，看到 WAVE_READY screen 后立即追加余下索引，不必等首块，也不必向作者询问。若只能分到较少整机，初始就设置 NODES 为实际台数且统一使用 0 至 NODES−1，最好接近 8 台，首轮规模不会自动缩小。资源不足时不要让单台独跑原本的整组计划。

所有节点会自行封存回执、切换阶段、复查并结束。每轮都打印 WAVE_READY，**仅第一轮涉及提交，后续不再起节点**。无需手工操作、轮询 GitHub 或等待中间答复。不要通过不同目录重复执行。若有人工暂停要求，按现场安全流程暂停并保留现场。

## 3　只回一次文字

任一故障、PAUSE、未核验回执、非零退出或节点丢失，禁止追加或手工恢复。不得再执行 launch。先查 status。只在 WAVE_DONE 且所有节点正常退出后执行一次 finish 汇总跨节点的所有阶段。两者均只读，不启动模型，可用同一 CPU 环境和原登记变量。

```bash
bash night/run.sh status
bash night/run.sh finish
```

按[匿名文字回报](../docs/SYNC.md)返回 finish 的各阶段完整段及调度账。报告较长可分段。只发文字，不发附件、stdout 全文、内部编号或原始材料。
