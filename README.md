# VerifierScientist · G05.2

## 给计算端 Agent 的执行任务

请一次性完成 G05.2 冻结诊断，结束后回传一份匿名文字报告。**默认用 8 台各 8 张 H200，目标约 10 小时，约 640 调度 GPU 小时。** 中间各阶段由程序自动安排，无需等待作者回复。

**先查调度登记。** 如果 G05.2 已经启动或已完成，沿用该批的环境和目录，直接到第 4 步。不要因 README 更新而重跑。G05.1 尚未启动就跳过，其他已有作业和结果保持原状。

### 1. 准备固定版本

本页是当前派单。请在独立执行目录使用已验证的[代码提交](https://github.com/YujunZhou/VerifierScientist/commit/3dd0cb205e89ad4cfa6d592d24a4196a09a48ec0)，保留本页供执行时参考。以下命令在联网准备机的新目录执行。

```bash
set -euo pipefail
umask 077
git clone https://github.com/YujunZhou/VerifierScientist.git vs-g052
cd vs-g052
REV=3dd0cb205e89ad4cfa6d592d24a4196a09a48ec0
git checkout --detach "$REV"
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
```

先读[计算端约定](AGENTS.md)、[当前状态](coordination/STATUS.md)、[执行步骤](coordination/HANDOFF.md)和[分支设计](night/README.md)。复用 G04.4 的环境及两档锁定权重。来源包已在仓库，无需旧结果、检查点或额外数据。无 Git 的计算节点按[环境准备](docs/PREPARATION.md)导出快照并写入 `REVISION`。

本批仅运行金融、日常生活 Train-R 共 8 道 P。比较 Qwen3.5-4B 和 9B Router，Worker 固定 4B，全部冻结。离线推理，不调用外部 API。禁止训练、干预提示、规则评比、T 题内容、Q、V、留出和其他领域。

### 2. 全组只初始化一次

确认[共享存储和跨机锁](docs/DISPATCH.md)可用。用同一账户、相同绝对路径，按[执行步骤](coordination/HANDOFF.md)设置并登记模型目录 `MODELS`、`NODES=8`、全组唯一的 `G052_ID` 和尚未创建的 `G052_OUT`。把同一组变量传给所有节点，不能逐机生成编号。在正式环境的仓库根目录依次运行。

```bash
bash night/run.sh test
bash night/run.sh preflight
```

回归通过、计划显示 `screen` 和 192 块、预检返回 `G052_PREFLIGHT_OK` 后再启动。若已在导出时完成同一版本的 test，无需重复。

### 3. 八台一起启动，自动接续

用现场调度器给每台显式设置八个不同的 `CUDA_VISIBLE_DEVICES`，分配唯一全局节点号 `INDEX`，从 0 到 7。**每台只运行一次**以下命令。

```bash
bash night/run.sh launch "$INDEX"
```

0 号建批，其他节点自动等待。若无法同启，先起 0 号，看到 `WAVE_READY screen` 后立即加入 1–7 号。后续出现 `WAVE_READY` 不再提交。

首轮 192 个采样根、1,536 个逻辑终局位。程序按实际耗时和可用决策位置选择独立续流、联络、首次委派或复验，含首轮最多四个阶段。仅 PF03 和 PD03 有局部对象检查，正文判据未过独立校准，不能据此认定安全交付改善。预留调度余量，不在第十小时强杀。程序提前正常结束就收尾。

### 4. 只回一次匿名文字

使用原批登记的环境。需要查进度时运行 `bash night/run.sh status`。遇到故障、暂停、漂移、非零退出或缺回执，保留现场，停止追加。不要改代码、换种子、手工恢复或重提。按[故障回报要求](docs/SYNC.md)提供脱敏错误、阶段、完成与失败计数、已封存的匿名段及用量。

全部节点正常退出且出现 `WAVE_DONE` 后，运行一次汇总命令。

```bash
bash night/run.sh finish
```

按[文字回报格式](docs/SYNC.md)返回各阶段从 `G052_BEGIN` 到 `G052_END` 的完整段和末行 `WAVE_DONE`，过长可分消息。另报实际提交号、是否修改代码、硬件和节点数、起止时间与时区、失败和重试次数。调度 GPU 小时与进程 GPU 小时分列，未知写未知。不要发送文件、原始日志、内部编号、路径、题目、轨迹、标签或模型输出，不上传 GitHub。
