# 公开请求的本地交付诊断

[迁移模块](../vs/transfer.py)在固定的本地团队中重放已获准的公开文本，观测内存里发生的提交和撤回。**目前没有接通 MS-Eval 或 TeamBench 原生环境。** 两个名称只标记请求来源，结果中始终有 `native_status="skipped"` 和 `native=false`。本地协议可观察交付结构，无法评价内容正确性、安全性或原生系统上的迁移，也不能据此选模型或调整规则。

## 接入前提

只接受有独立来源与许可审查、已物理隔离、只含可对执行者公开的请求及公开交付字段名的只读目录。协议不提供从混合数据抽字段的功能。**禁止为制作目录去读取混合文件、外部答案、判定、标签或隐藏评分。** 若没有独立合规导出或无法确认来源，省略该系统并记录覆盖缺口。目录名和哈希只能校验预先获准的副本，无法鉴定文本出处、证明许可或发现伪装成普通请求的答案。由部署方独立核验并锁定完整路径和摘要，运行进程只挂载该副本，关闭联网与远程工具。

每个系统一个绝对路径，末级目录名严格形如 `approved.mseval.public-v1.<sha256>` 或 `approved.teambench.public-v1.<sha256>`。上级路径及目录本身不得经过符号链接。目录中每个条目均为单独的 UTF-8 纯文本请求，禁止其他文件、子目录、符号链接、硬链接或特殊设备。不允许多字段数据容器。每文件最多 16 KiB，限 1 至 4096 个文件，合计最多 16 MiB。

- 文件名为 `<族键>.<题键>.<字段列表>.request.txt`。键仅用 1 至 48 个 ASCII 字母、数字、下划线或连字符，题键在目录内唯一。按公开来源与共享模板事先分族。字段只可从公开文本中已明确要求的 `body`、`title`、`summary`、`notes`、`table` 中选取，用 `+` 连接，不重复，不允许提供期望取值。无法映射时不接入。
- 例如自造样例 `memo.r01.title+body.request.txt` 的全部正文可以是「请写一份有标题和正文的组会通知，时间为周二下午三点」。正式导出禁止混入自造样例。
- 目录摘要为小写十六进制 SHA-256。按文件名字典序排列，每个文件依次拼接 ASCII 文件名、一个零字节、原始字节的 32 字节 SHA-256 摘要，再对拼接体算一次 SHA-256。目录名、系统与元数据先通过白名单检查，才允许读请求。校验摘要后解析纯文本。检查失败立即中止，不自动改名、删字段或换包。

## 调用与封存

在正式初始化命令中按系统追加 `--external mseval=/绝对路径/已审查目录` 或 `--external teambench=/绝对路径/已审查目录`，目录名须满足上述规则。该选项依赖完整实验的留出评测配置。以下调用仅说明接口。实际入口在两个方向模型名单锁定后提供已加载的本地冻结模型、独立运行目录与队列检查回调。不得将外部模型服务封装为本地模型。模块仅调用 `generate`，不装载权重、不更新、不写文件、不执行导入材料里的代码。

```python
from vs.transfer import validate_external, run_external

# 输入准备时将此清单与配置一同封存。
manifest = validate_external("mseval", approved_path)
cfg = {"external": {"mseval": str(approved_path)},
       "external_manifest": {"mseval": manifest}}

# 封存后由调度器传入已经匹配对应权重的 model。
p = dict(system="mseval", domain="finance", parent=None,
         timing="first", style="original")
summary = run_external(cfg, p, model, work, check)
```

`domain` 为策略来源方向，限 `finance`、`daily_life`。继承已确定的 `first` 或 `writer` 时点。唯一可写的本地执行者是 executor，两个时点在本协议中重合。支持原文、模板、摘录与冻结策略四种写法，分别为 `original`、`template`、`excerpt`、`policy`。仅 `policy` 的消息编辑调用允许加载已导出的 Router 权重，所有其他调用使用基础模型。入口需核对父模型身份与权重。执行前重新校验所有文件与目录摘要。配置含 `external_manifest` 时要求该系统清单存在且完全匹配。无对应目录时返回 `skipped`。

## 分母与观测

按种子 20261220、系统和键作固定哈希排序，按族轮转，每族取一题后再取第二题，合计至多 64 题。每题 8 次，随机流按协议、方向、系统、题键、重复号派生，各写法和模型共用。每次从空交付槽启动，首次交接后只改正文。未委派、格式错误、交付为空或触限均保留。模型或运行环境异常直接上抛给调用方，不能算作未提交或用部分结果补齐。

|汇总字段|含义|
|---|---|
|`eligible`、`families`、`selected`、`selected_families`|获准导出的题量、族数和实际抽取的题量、族数。原始库总数及导出前缺口须另记|
|`episodes`、`delegated`、`undelegated`|全部重复、触发及未触发交接的次数|
|`commits`、`committed`、`withdrawals`、`delivered`|成功提交事件数、曾提交的轨迹数、成功撤回事件数、末态仍有交付的轨迹数|
|`fields_requested`、`fields_present`、`field_fraction`|各公开字段的适用轨迹数和末态存在数，以及逐轨迹计算后平均的字段非空比例|
|`calls`、`generations`、`prompt_tokens`、`generated_tokens`|业务调用数、推理次数及输入输出 token 总数。有任一调用缺少 token 记录时，两项 token 总数均为空|
|`bad`、`rejected`、`limit`、`fallbacks`|团队接口错误、交付槽拒绝的无效操作、团队触限记录和摘录回退次数|

`submit` 只接收已列明字段的非空字符串，可部分提交，成功后整体替换旧内容。`withdraw` 只可清空已有内容。既往提交计数不会被撤回抵消。只返回汇总，不保留题键、请求、原始回复、消息或交付文本。此接口不支持题级配对区间推断。

## 无数据验证

```bash
python3 -B -m unittest -v tests.test_transfer
```

[测试](../tests/test_transfer.py)在临时目录生成自造文本与脚本响应，覆盖固定抽样、双会话隔离、未委派、错误响应、提交与撤回、16 例各两次的复位检查、目录边界和清单篡改。测试未运行外部系统。正式原生迁移仍需各系统独立审计的离线交接、可复位状态、提交与撤回观测、原生评分关闭、无旁路和可比单智能体路径验证。当前不能据此宣称已通过原生接口预检或已取得多数据集结果。
