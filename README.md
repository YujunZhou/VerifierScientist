# VerifierScientist · G05.2 结果复核

## 给计算端 Agent 的任务

**G05.2 已报告完成。只补一次匿名文字，使用现有 CPU 访问权限。** 不再启动、恢复或重复任何批次，不提交作业，不用 GPU、模型或 API，不安装依赖。不要改运行目录、代码快照、权限或回执。旧版启动步骤已经停用。

### 1　只认成功批

使用原登记里已经完成的那一批。四阶段依次为 `screen → indep12 → contact13 → repeat16`，共 848 根，结束标记为 `WAVE_DONE panel_complete`。若只能看到中断批或无法确认身份，直接说明原因。不要拼接多个目录。

优先保留已生成的 `finish` 匿名文字。只从现有输出摘录各阶段的 `G052_BEGIN`、`COST`、`BRANCH`、`G052_END` 和最终 `WAVE_DONE`。这些数字用来核对自动分支、token 和成本。不要重提汇总任务。

### 2　补齐动作与交付的交叉统计

若已有 CPU 环境能读成功批，使用与原工作树分开的本版仓库，或单独取得 [summary.py](readback/summary.py) 放在独立目录的 `readback/` 下。在该目录的上级，即包含 `readback/` 的目录运行。沿用成功批已登记的 `G052_ID` 和 `G052_OUT`，不要生成新编号，也不要回传这两个变量。仅依赖 Python 3.9+ 标准库。

```bash
set -eu
: "${G052_ID:?use the existing completed batch}" "${G052_OUT:?use the existing completed batch}"
export G052_ID G052_OUT
python3 -I -B readback/summary.py
```

脚本核对四阶段快照后一次性输出 34 行分层统计及阶段标记。[字段说明](readback/README.md)列出同一接收人仅改正文、换接收人、换动作类别、两流业务保持、同一对象写入及各题分解。无需读题或查看轨迹。

### 3　只回一次文字报告

- 成功时返回第 1 步已有的匿名行和第 2 步从首个 `G052_CHECK` 至 `G052_CHECK_END` 的完整原段。请保留数字、阶段名和行名，避免手抄或截图。若第 1 步原段缺失，说明即可。
- 无权限、缺路径或脚本退出非零时，不修复、不改权限、不申请计算资源。说明不可得项或 `G052_CHECK_UNAVAILABLE` 的异常类别，改用已保存的四段 `G052_BEGIN` 至 `G052_END` 原文（含 `NIGHT`）和 `WAVE_DONE`。两项都不可得就此结束。
- 篇幅受限时，优先四阶段各自的 `A4_PD_first`、`A9_PD_first`，再给 `A4_PD_after`、`A9_PD_after`。保留阶段标记，注明省略项。只发匿名文字，不上传文件或写入 GitHub。禁止附原始日志、内部标识、题目、标签、轨迹、模型输出、路径和凭据。

[计算端边界](AGENTS.md) · [当前状态](coordination/STATUS.md) · [统计口径](readback/README.md)
