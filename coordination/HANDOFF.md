# 给执行端 Agent 的交接

本轮只需读权限。研究方通知后手动获取指定提交。准备机可联网下载依赖和权重，计算节点只使用本地 GPU。不要轮询 GitHub、配置上传凭据或替换正在运行的副本。

## 新批次取得固定版本

第一次按[首页](../README.md)克隆。已有仓库仅在干净的准备目录中更新 main。若当前分支是 main 且没有未提交修改，可在收到通知后手动执行 `git pull --ff-only origin main`。运行中的副本保持不变。`REV` 取研究方给出的完整提交号，`CODE_ROOT` 为仓库外的代码副本父目录。若本地已有同一版本，复用完整副本。

```bash
set -euo pipefail
umask 077
: "${REV:?}" "${CODE_ROOT:?}"
git fetch origin main
git rev-parse --verify "$REV^{commit}"
test "$(git rev-parse "$REV^{commit}")" = "$REV"
mkdir -p "$CODE_ROOT"
mkdir "$CODE_ROOT/$REV"
git archive "$REV" | tar -xf - -C "$CODE_ROOT/$REV"
cd "$CODE_ROOT/$REV"
printf '%s\n' "$REV" > REVISION
(cd bundles && sha256sum -c SHA256SUMS)
```

## 运行顺序

1. 检查同一实验是否已有 RUN。新批次使用独立目录，按[首页](../README.md)准备环境、下载模型、离线自检。第一次操作前记录提交、模型清单、可用 GPU、计算端资源限制和共享盘空间。检查旧环境变量，禁用旧版 full、终评和额外 Worker。
2. 只初始化一次。所有节点指向同一份 RUN。全批最多并发组数 `MAX_JOBS` 由执行端确定。先用一组八卡跑预检。根据就绪任务数和实测速率逐步扩组，不把一百张卡整批预留等待。2,000 卡时是参考值，不填入 `GPU_HOURS`。
3. 通过检查的方向自动继续。没有人工回复时按[分支表](../docs/PROTOCOL.md)继续全部可执行任务。禁止为了继续训练而放宽门槛、重抽种子或打开终评。保留所有尝试与完整快照。
4. 预检、R 检查、各正式臂结束时记录进展与消耗。`bash run.sh report` 刷新本地快照。检查 `BUDGET.md` 的总占卡与任务用量，接近或超过参考值只作记录。卡时异常时核查进程占用与调度器账单。
5. 各领取进程结束后，按[本地报告](../docs/SYNC.md)检查完整性。交付本地摘要，列出两个方向的实际状态、停止原因、配对差、规则变更和下一轮建议。不自动启动 23 或 37，不上传任何新结果。
