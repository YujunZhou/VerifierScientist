# 两边 Agent 如何交接

把 [仓库首页](https://github.com/YujunZhou/VerifierScientist) 发给执行端的 coding agent。它从 [AGENTS.md](../AGENTS.md) 开始，先了解 [现状](STATUS.md)、[历史依据](../results/README.md) 和 [实验分支](../docs/PROTOCOL.md)，再按 [部署步骤](../README.md) 操作。无需转交研究端的聊天记录。

## 研究端发给执行端

研究端在主分支维护本页和 STATUS.md。写清已验证的结果、仍未解决的假设、适用批次、允许改变的内容，以及何时需要另开批次。历史参考只收录核对过的汇总。

首次拉取后记录 `git rev-parse HEAD`。为每个正式批次保留固定代码副本。不要在计算目录直接执行 git pull。以下命令只在有网络的准备机或中转机上运行。CONTEXT 是仓库和 RUN 之外的独立私有目录。

```bash
export CONTEXT=/private/vs-context
python3 scripts/sync_context.py --dest "$CONTEXT"
cat "$CONTEXT/CURRENT.md"
```

需要持续接收更新时，由一个中转进程执行下行命令。仅允许 SSH 的环境可以加 `--ssh`。

```bash
python3 scripts/sync_context.py --dest "$CONTEXT" --watch 300
```

每 300 秒检查一次公开 main 的提交号。发现新版本才保存新的文档目录，按提交号分开。新快照齐备后原子更新 CURRENT.md。同步失败保留上一版，下一轮重试。它不执行远端代码，不处理暂停指令，也不自动修改任何训练配置。中转机和 Agent 没有共享存储时，可转交 CURRENT.md 和对应提交号的文档目录。完全断网时只能离线交换。

执行端 Agent 每次启动、查看新报告和准备新批次前读取 CURRENT.md 指向的 STATUS.md。可按下列方式比较两版记录。文档有变化时，先核对适用批次。若涉及模型、训练奖励、阈值、数据或代码，另立新版本并保留旧批次。

```bash
diff -u "$CONTEXT/$OLD_REV/coordination/STATUS.md" "$CONTEXT/$NEW_REV/coordination/STATUS.md"
```

## 执行端回传研究端

1. 预检、首个 R28、R112、各方法选型和终评结案时，查看 `$RUN/outbox/INDEX.md` 与 `DECISIONS.md`。任务卡在 reports 下。无需手抄每条轨迹。
2. 已有获准的独立私有结果仓库时，用 [汇总端命令](../docs/SYNC.md) 常驻同步。研究端首次可用下面命令拉取 results 分支。不同批次各用独立目的地，PRIVATE_SSH 不能指向公开代码仓库。
3. 没有独立私有仓库时，默认本地留存。按 [离线历史包](../docs/SYNC.md) 导出经核验的汇总，经获准的私有渠道交付。未配置中转进程时没有自动回传。无需等另一端看完再跑下一个已授权任务。
4. 未解封目标只报告状态。异常仅报类型、影响范围、重试次数、还能继续的分支及所缺权限。不得将原始异常、机器地址、逐题记录或输入包发布到公开 GitHub。

```bash
git clone --single-branch --branch results "$PRIVATE_SSH" "$REVIEW"
git -C "$REVIEW" pull --ff-only
cat "$REVIEW/results/INDEX.md"
cat "$REVIEW/results/DECISIONS.md"
```

研究端看到新结果后更新 STATUS.md 中的已验证事实和下一批决定。实时暂停、恢复、调序或取消走 [本地控制](../docs/DISPATCH.md) 或受保护的私有 control 分支。公开文档不具有控制权限。

## 首次回报和异常摘要模板

以下内容只在私有渠道使用。没有测到的项目填“未测”，不要用零代替。

```text
批次号 / 代码提交 / 已读的状态页提交
主模型版本 / 备选 Worker 是否启用 / 输入校验
GPU 型号 / 并发上限 / 总卡时 / 截止
预检结论 / 首段耗时与峰值显存 / 当前完成、失败、等待数
两个来源方向的进度 / 触发或跳过原因 / 目标是否封存
报告位置 / 最近一次回传 / 下一项任务 / 仅需人工解决的问题
```
