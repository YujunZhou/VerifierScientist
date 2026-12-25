# 给执行端 Agent 的交接 · G02

> 请只跑本次 G02。保留原仓库副本、已有 RUN 和正在执行的作业。在准备机取研究端指定的 GitHub 版本，复用 Qwen3.5-4B 和已跑通的推理环境，按[运行说明](../g02/README.md)操作。优先安排 12 台各 8 张同型 H200 或 H100，资源不足时按可用整机数减组。新 OUT 只 prepare 一次，每节点一个入口。主批和按题触发的追加连续跑完，无需逐轮询问。不要另跑 G01、旧 screen、训练或终评，不使用外部 API。异常保留现场，正常完成后释放卡，按[交回要求](../docs/SYNC.md)私下发回 return.zip 和分配记录。无需附件和仓库写权限。

## 1　锁定交付版本

新目录按[首页](../README.md)克隆。已有副本只在干净、空闲的准备目录手动执行 `git pull --ff-only origin main`。原来为训练改过显存设置的副本保持不动。若指定提交已不是 main 最新版，可在新的空目录这样获取。

```bash
set -euo pipefail
umask 077
: "${REV:?研究端指定的完整提交号}"
mkdir VerifierScientist-G02-pinned
cd VerifierScientist-G02-pinned
git init
git remote add origin https://github.com/YujunZhou/VerifierScientist.git
git fetch --depth=1 origin "$REV"
git checkout --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
```

全批使用一份固定代码。保留完整 Git 副本或按[离线准备](../docs/PREPARATION.md)导出带 REVISION 的快照。无需切回旧版。不要覆盖当前批次代码，不轮询 GitHub。

## 2　先核对现场，再分配资源

1. 检查是否已存在本批 OUT。已有结果先验收，未完先查 `status`。确认模型、数据与代码版本、共享路径、硬链接及跨机锁。保留原配置和批次号。
2. 新批次在同一环境执行 `bash g02/g02.sh prepare` 一次，包含 CPU 自检。看到 `PREPARED` 后启动整机组。Slurm 已有整机分配时用 `slurm`，其他平台每台用不同编号运行 `node`。两种入口互斥，均不通过 torchrun 复制入口。
3. 实际卡型、分配起止和重启逐项记录。任一任务未完成时，不以部分结果替代全批。运行中可随时用 `status` 查本地进度。暂停、恢复和故障隔离见[运行说明](../g02/README.md)。
4. Slurm 正常完成时自动汇总，暂停时跳过。手动节点模式等所有节点退出后执行一次 `collect`。看到 `complete` 或 `complete_after_retry` 才交回结果。不要重复汇总覆盖旧包。
