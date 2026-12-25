# 结果只保留在执行端

运行节点断开外网，只使用本地模型、回环服务和获准的存储。新结果、日志、快照和缓存全部留在执行端。无需 Git 写入权限。研究方私下通知版本变化后，执行者在准备机按 [手动更新](../coordination/HANDOFF.md) 拉取代码。现有批次仍使用原代码和原目录。

## 本地记录

|位置|用途|
|---|---|
|`$RUN/campaign.json`|批次标识、代码摘要、来源包版本、每组卡数与 Actor 数。含本地路径，仅限执行端查看|
|`$RUN/BUDGET.md`|首轮总量参考、组占卡和任务卡时，两者不能相加|
|`$RUN/.dispatch/state.json`|整组并发上限、卡时、任务状态、各次尝试和控制记录。通过 `status` 查询，禁止手改|
|`$RUN/prefixes/`|同批次复用的自然委派前缀缓存，按领域隔离。仅限本批次使用|
|`$RUN/outbox/PILOT.md`|首个方向锁定后生成。列出通过或停止原因、B、N、h、冷却期、门槛和试训方式|
|`$RUN/outbox/INDEX.md`|完成、失败、跳过、等待和运行中的任务，以及允许查看的汇总|
|`$RUN/outbox/DECISIONS.md`|预检、扩量、规则选择和跳过原因|
|`$RUN/outbox/reports/`|单项报告。未解封的 V仅在总表显示状态|
|`$RUN/outbox/summary.json`|可供本地 Agent 读取的数值汇总|
|`$RUN/attempts/`|每次尝试的原始产物、veRL 日志、完整分布式快照和失败现场。保留在受控存储中|

每个 `RUN` 统一汇总各组的结果。默认训练组为同节点 8 卡，4 张供 veRL Actor，4 张独立做冻结推理。[队列说明](DISPATCH.md) 给出分组和卡时口径。对照 `status` 中的 `budget_notice`、`group_gpu_hours`、`active_jobs`、`active_gpus`、`gpu_hours` 和 `budget_seconds` 检查运行情况。另在执行端记录各节点的 `CPUS_PER_JOB`、设备型号、显存峰值、快照大小与可用空间。保留缓存和所有尝试，不把失败现场、模型、服务凭据或私有路径放入公开仓库。

在运行批次对应的原始代码目录中查看。先将 `RUN` 设为已有的绝对路径。如需重新汇总或验证本地报告，依次执行以下命令。验证程序检查文件清单、字段和汇总与 Markdown 的一致性。它不会传输文件。通过验证只说明记录一致。

```bash
bash run.sh status
bash run.sh report
python3 -m vs.audit --root "$RUN"
```

无需等待研究端的消息。未约定传递方式时，只要本地记录完整，队列就能正常运行。严禁通过仓库提交、Issue、PR 或远端控制分支传递新结果。研究端已整理的 [历史参考](../results/README.md) 单独保留。
