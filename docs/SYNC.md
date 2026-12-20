# 结果只保留在执行端

当前不配置任何结果传输。无需 Git 写入权限。研究方私下通知版本变化后，执行者按 [手动更新](../coordination/HANDOFF.md) 拉取代码。此操作不涉及实验结果。

## 本地记录

|位置|用途|
|---|---|
|`$RUN/campaign.json`|批次标识、代码摘要、来源包版本与运行配置。含本地路径，仅限执行端查看|
|`$RUN/outbox/INDEX.md`|完成、失败、跳过、等待和运行中的任务，以及允许查看的汇总|
|`$RUN/outbox/DECISIONS.md`|预检、扩量、规则选择和跳过原因|
|`$RUN/outbox/reports/`|单项报告。未解封的目标仅在总表显示状态|
|`$RUN/outbox/summary.json`|可供本地 Agent 读取的数值汇总|
|`$RUN/attempts/`|原始产物、快照、运行失败现场。保留在受控存储中|

在运行批次对应的原始代码目录中查看。如需重新汇总或验证本地报告，一次执行以下命令。验证程序只检查文件清单、字段和汇总与 Markdown 的一致性。它不推送文件，也不证明研究结论成立。

```bash
bash run.sh status
bash run.sh report
python3 -m vs.audit --root "$RUN"
```

无需等待研究端的消息。未约定传递方式时，只要本地记录完整，队列就能正常运行。严禁通过仓库提交、Issue、PR 或远端控制分支传递新结果。研究端已整理的 [历史参考](../results/README.md) 单独保留。
