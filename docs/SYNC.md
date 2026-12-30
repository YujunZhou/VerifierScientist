# G06.1 匿名文字回传

[首页任务](../README.md) · [字段含义](../holiday/RECEIPT.md) · [研究状态](../coordination/STATUS.md)

**仅从已保存的匿名汇总中复制。不要运行 `finish` 或其他命令。** 只取 `f2a7364` 第二批（整批登记 4 个节点）的 `native`，不合并批次，不需要其他队列。

|阶段|从这一行开始|至这一行结束|
|---|---|---|
|首次筛查|`G06_BEGIN native screen`|`G06_END native screen`|
|新随机流复测|`G06_BEGIN native fresh2`|`G06_END native fresh2`|
|更换编辑模型|`G06_BEGIN native transfer2`|`G06_END native transfer2`|

完整段包含两端及中间原有的 `COST`、`TOTAL`、`BRIEF_KEY`、`BRIEF`、`ACCEPT_KEY`、全部 `ACCEPT`、`SENS_KEY`、`SENS` 和 `ROUTE`。保留原始顺序、表头、数字、负号及换行。可用每阶段一个纯文本代码块，说明写在块外。最后附现有的 `G06_CLOSED native` 或 `G06_PARTIAL native` 原行。

若只保留部分内容，请带阶段名贴已有的 `ACCEPT_KEY` 和 `ACCEPT`，注明缺失。若仅有 `G06_UNAVAILABLE`、未保存、不可访问或来源不明，回复“无可用匿名段”即可。不得更改权限、尝试恢复或重新生成。

只通过原沟通渠道回复。不要发送截图、文件、`DETAIL`、原始日志、错误栈、内部标识、题目、工具参数、轨迹、标签、模型输出、路径、主机信息或凭据。不要向 GitHub 上传结果。
