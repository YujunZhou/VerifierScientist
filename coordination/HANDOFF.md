# G04.2 一次交接

[状态](STATUS.md) · [环境和导出](../docs/PREPARATION.md) · [共享盘](../docs/DISPATCH.md) · [失败恢复与回报](../docs/SYNC.md)

## 先检查现场

按[状态表](STATUS.md)核对收到的完整提交、已有批次和 OUT。已有 G04.2 就复用其范围和路径，不再 prepare。若没有，使用独立的干净检出或附 REVISION 的全量离线快照。准备、计算和汇总必须能用同一用户身份访问同一绝对路径。计算端继续沿用原来可读私有文件的授权作业身份。务必留存各节点标准输出直到回报完成。

## 初始化一次

在仓库根目录激活 Python 3.11 环境，把路径换成现场路径。MODELS 下有锁定的 Qwen3.5-4B 和 Qwen3.5-9B。若缺失，见[准备机说明](../docs/PREPARATION.md)。检查跨机锁和文件可见性。OUT 应当是尚不存在的共享目录，放在代码、模型与其他批次目录之外。

```bash
set -euo pipefail
umask 077
export MODELS=/private/models
export OUT=/shared/private/vs-g04-02
export NODES=10
python -B g03/dual_models.py verify --root "$MODELS"
# 本次从 G02/G03 接续，执行完整范围
export SCOPE=all
bash series/series.sh test "$SCOPE"
bash series/series.sh prepare "$SCOPE"
```

prepare 在 CPU 上验证四个包的摘要、模拟测试、题单、版本、采样器源文件和两份权重。检查 PREPARED 和组数。test 显示 all 928 块或 extra 560 块。不可为通过检查而更改校验清单。

## 运行一批

每台同型号八卡机器只启一个入口进程，传入全组唯一的十进制编号 0 到 NODES−1。建议用 10 组，按现场取 1–12 组。传播上述环境变量、同一代码目录和本地私有 TMPDIR，调度器显式给每台分配八个不同的 CUDA_VISIBLE_DEVICES。首次使用新环境时可先启动编号 0 的一台，看 status 中 completed 开始增长后再让余下编号加入同一批次。先行组已经执行正式块，勿为试机重开 OUT。如果已整批分配好资源，允许一次并发。

```bash
# 每节点一次，INDEX 由调度器设置，例如首节点为 0
bash series/series.sh node "${INDEX:?set zero-based index}"
```

若已有合适的 Slurm 整机分配，也可只执行一次 `bash series/series.sh slurm`。两种入口二选一。脚本不申请新资源。已领取块按原配置运行，空闲组退出后及时释放。失败、被暂停或部分完成时不要当作完整结果。独立模块可继续。

## 运行中

用 `bash series/series.sh status` 读进度。不要按模块手动分机。组内八路从共享队列取块。独立模块可并发，同一根的复验、相同目标的不同规则评审由同一执行进程按[预设顺序](../series/DESIGN.md)完成。无人跟进时继续领取。明确收到暂停指令时按[状态与恢复](../docs/SYNC.md)处理。

## 收尾

最后一个正常完成汇总的节点在退出前打印 `SERIES_REPORT_BEGIN` 到 `SERIES_REPORT_END`。在计算身份可读期间确认编号各段齐全。日志漏印时，在同一授权身份下所有进程退出后用 `bash series/series.sh collect` 重印，无需模型或 GPU。只回传各段文字和[调度记录](../docs/SYNC.md)。不需要对方读取本地路径。D、E 的复测和 F 之后的 G、H 已包含在本次任务。程序自动执行，中间无需人工放行。等所有可执行块结束后释放资源。不得自行启动下一批。

## 版本核对

只在收到新派单且无作业使用的干净准备机副本中手动更新。跟踪 main 时可用 `git pull --ff-only`，再用 `git rev-parse HEAD` 核对完整 SHA。若 main 已前移，另检出派单指定提交，不用最新 HEAD 代替。无 Git 时从已核验的提交导出并写 REVISION。
