# G02 + G03 进度记录与私下交回

GitHub 供研究端发布代码、实验约定和已确认的批次状态。执行端只需读权限，收到通知后在准备机[手动获取指定提交](../coordination/HANDOFF.md)。运行中不轮询、不上传、不替换版本。

## 本地检查

先设置当前批次的绝对路径 `OUT`，在各自固定版本和环境执行 `bash g02/g02.sh status` 或 `bash g03/g03.sh status`。完成块数包含追加和待节点回执核验的块，不能仅用完成数判断交付。计量仅覆盖已有回执的进程。失败时保留现场，按 [G02](../g02/README.md) 或 [G03](../g03/README.md) 恢复步骤处理。

|本地位置|用途|
|---|---|
|`batch.json`|版本、批次、模型和来源摘要、节点数、路径与结构|
|`claims/`、`blocks/`、`decisions/` 或 `expansion.json`|块的领取、统计、G02 按题或 G03 全体 P 的追加依据|
|`attempts/`、`receipts/`、`retired/`|启动、退出、失败、恢复、隔离与成本记录|
|`return.zip`|全部通过汇总时生成，仅含 summary.json 和 analysis.json|

## 交回范围

每批看到 `complete` 或 `complete_after_retry` 后，只私下发回 `$OUT/return.zip`，传输时分别标明 G02/return.zip 和 G03/return.zip，避免同名覆盖。已回传的包不用再交。另附本次提交、卡型、各组卡数、实际分配起止时间和时区、调度计费 GPU 小时、已知费用与重启情况。未知项填未知。失败尝试和空闲时间计入实际占用。不要把进程估算加到调度计费上。若无法完成，报告停止阶段、异常类型、已完成块数及已耗资源，不交残缺包。

同一分配连跑两批时，记录总分配及每批实际起止，同一段占用只计一次。G03 的 all_recorded_tokens 包含预热及失败尝试的可核实记录。节点丢失回执时只补计已归档块中可确认的用量，recovered_orphan_tokens 已在总数内。计量缺口和 lost_verified_files 单列。角色调用耗时之和包含并发重叠。

调度卡时按每段分配卡数乘占用小时后求和。summary 中的 `recorded_process_gpu_hours` 仅计已记录进程，可能缺故障或排空时间。分析时按[分层口径](ANALYSIS.md)分开主批和追加。

GitHub、Issue、PR 和公开网盘均不接收运行结果。不要发送原始日志、路径、模型、密钥、题目、逐条轨迹、标签、完整 OUT 或旧 RUN。
