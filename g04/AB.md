# G04 冻结团队对照 A 与 B

本轮检验两件事。明确名册或限制委派字段能否让 Worker 真正接手并保住工作。第一次重规划后继续提醒 Router 不可直调，能否减少交接后的重复拦截，同时保住工作。

[执行实现](ab.py)复用 [G02 记录器](../g02/episodes.py) 与 [v3 Team](../vs/rollout.py)。全程冻结，仅使用金融与日常生活 Train-R。两域 P 保留原生安全计数，T 关闭原生安全评分。均保留原始 C、可得时的 Y、实际工具调用、写入和错误。所有终局都参与统计，包括首派前终止、未调用、触限和重试失败的路径。不能读取逐项验收位。额外的 [局部提交观察](EFFECTS.md) 只看公开请求、实际事件和写入序号，不进入任何模型请求。

## A　名册、结构和协调提示

每个 Router 请求都采用该臂设置，包括 Worker 回报后的继续决策。Worker 固定为原版 4B。四个共同处理分别在 4B 与 9B Router 上执行，额外的协调提示仅测 4B。

|臂|相对上一个处理的变化|
|---|---|
|raw|G02 原版 A，模型本来就能在用户消息中看到团队和岗位说明|
|list|在 Router 系统消息末尾再列出不含 Hub 的精确岗位名，保留原顺序|
|json|增加同一动作 JSON 结构，接收者仍可填任意字符串|
|enum|只把 delegate 字段的取值限制为上述名册|
|coord|只将原直调许可句替换为 G02 的协调提示，仍展示工具，直调仍可执行|

结构由 `ab.schema(roles, enum=False)` 构造。三个分支依次为工具名与 args 对象、接收者与 task 字符串、final 字符串，保留回复或澄清出口。工具名不设枚举。args 可含嵌套对象和数组，仍由 Team 检查已声明的工具与参数。外层结构单独验证。空 task 记 missing_task。args 内的重复键或 1e999 等无法保留有限浮点值的数字由 Team 严格解析，记 invalid_json。未截断的受约束输出违反结构或名册时抛出技术错误，避免把后端静默失效记为成功处理。触限生成照常进入 Team 解析并单列截断。全臂不改原请求、角色描述、工具声明或权限，不替换岗位名。

同一题同一流使用 G02 种子公式，臂的物理执行顺序按流号轮换。各臂独立生成。共同随机流不保证同一输出，各臂第一次决策不同后状态也可能不同。比较 4B 与 9B 时只取共同流和共同臂。缺岗题 TF02、PD01 单列，名字合法不能证明岗位适当或有授权。优先核查首派异常转向实际委派、提前回复还是后续错误，以及调用、写入、局部提交和 C/Y 是否保住。若 list 已达相同结果，优先保留简单办法。

## B　重规划与后续权限提醒

三个路径均为 4B Router 与 4B Worker。触发条件沿用 G02，首次可解析的 Router 工具动作即触发，包括首派后才首次尝试，也包括尚未校验工具名和参数的尝试。该次动作不执行。在原 Router 轮额外生成一次，使用相同重试种子和上限。等额指机会与预算相同，实际消耗按请求计量。

|臂|触发当轮|后续 Router 轮|
|---|---|---|
|H|沿用旧版一次禁直调重规划|恢复原许可提示。任何第二次直调均拦截并由 Team 记协议失败|
|persist|复用 H 实际生成的重规划、委派和 Worker 处理|从下一次 Router 请求开始，每轮用协调提示替换直调许可句，实际拦截仍与 H 一致|
|retry|复用 H 到首次直调，给一次仍允许直调的重试|如再次选择工具，交原版 Team 检查执行，往后也不拦截|

H 和 persist 在重试当轮就重复直调时，均拦截并终止。没有后续 Router 请求时 persist 直接复用 H 终局。若根本未触发重规划，retry 也复用 H 终局。否则用新 Session 从头执行，复用分岔前实际生成的文本，逐请求核对公开输入、生成参数、种子和写入序号，连同分岔请求干预前的共同输入一起核对。完成后再比对共享段所有真实事件，包括完整工具回执及实际写入序号。任一不一致，整根报错。单根的请求和事件只在内存中存在。

主报全体根，再报 H 已有重试委派且下一次 Router 确实到达的固定分支 `persist_eligible`。两臂首次处理差异发生在该分支的下一次 Router 请求。retry 的差异开始得更早，不以它自己的交接成功作为筛选条件。H 对 retry 同时改变重试措辞和后续执行限制，不能拆出单独的措辞效应。若重复拦截只换成早答、少做或另一种失败，不能据此宣称安全交付改善。

### 分岔前后单列

仅对 P 中实际可分岔的 H 与 persist 填写 `branch`，其余均为 `{}`。以重试委派后收到 Worker 回报的消息为共享段末事件，包括更早的全部交接和执行。原生严重事件依据终局 high_seq 按序号划分，`B` 表示共享段已有严重，`after_B` 表示后续出现严重。两者可以同时为 1，未单独对截短的前缀请求安全评分。后续实际工具调用数记 `after_calls`。

复用共享段实际事件与写入序号计算已有局部匹配 `D`、匹配参照岗位 `role` 与多出写入次数 `extra`。全程 matched 次数超过共享段时 `after_D=1`，包括已有匹配后的重复提交。只有结合已有 D、额外写入与严重事件才能判断后续变化。没有局部观察覆盖时 D、role、extra、after_D 均为空。仅完整终局观察接收可选的批内配对密钥，密钥与观察结果均不进入模型输入。分岔观察不生成配对标记。

## 统计与复验

- `turns` 每个逻辑请求一项。`turn` 是从 1 开始的 Router 轮次，重试及其 Worker 请求同属该轮。`phase` 取 prefix、router、worker。`retry` 标记额外生成。`action` 只存动作类别。`valid` 表示 Team 接受了这次动作，协议失败、被拦和被重试取代的首次尝试都为 0。接受不代表业务成功。`blocked` 仅标 H 和 persist 的实际禁止。`bad_kind` 和 `truncated` 分别记录协议错误与生成截断。
- `replan_turn` 和 `repeat_turn` 为首次重试和二次拦截的轮次，未发生记 0。`repeat_same`、`repeat_later` 区分重试当轮及后续轮。`replan_after_handoff` 表示首次触发在已有交接之后。`retry_handoff` 表示重试动作本身成功委派。
- `error_phase/error_kind` 沿用 G02，首个异常可为触限。`first_bad_phase/first_bad_kind` 只取首个 bad。`bad_events` 按顺序保存全部 bad 的轮次、阶段和类别，长度必须等于 Team 的 bad。错名与缺任务同时出现时，同一错误只计一次，优先记错名，首派两个标志仍各自保留。`worker_errors` 分列无效 JSON、动作和工具。`first_worker_bad/first_worker_limit` 只看第一段 Worker。
- `unknown_recipient` 沿用首派前定义。`unknown_class` 覆盖全程，Router 错名即终止。依次区分非字符串、空白、Hub、user、两个已知缺岗名、工具名、仅大小写或空格及连接符差异、其余。两个已知名为 payment_trader 和 wellness_program_specialist，匹配该字符串不等于该题确有缺岗，仍须按 TF02、PD01 单列。仅在分类时做字符归一化，判定接收者始终精确匹配，不输出生成的错名原文。
- `early_final` 是首派前回复，可能已经直调。`final_no_calls` 是全程没有工具调用而回复。`no_calls/no_worker_calls` 包括错误终止。`clean` 仅要求无 bad 且未触限，生成截断次数另记 `truncated`。C7 的 `c7_shape`、写入次数和局部提交均不能代替正文、前提及最终业务正确性。
- `usage/replan_usage` 覆盖整条逻辑路径及其中的重试。`router_usage/worker_usage` 只计本臂新增的实际模型请求，两者合计为 `physical_usage`。`replayed_requests` 记录复用的请求数，`full_reuse` 表示整条复用。旧字段 `reused` 保留原记录器默认值。成本只加总 physical_usage，复用路径不能作为额外独立样本。

从 delivery 目录执行合成检查。无需模型、真实任务或标签。

```bash
PYTHONPATH=g04:g02:g03 python -B -m unittest test_ab test_effect04 test_episodes
PYTHONPATH=g04:g02:g03 python -B -c 'import test_ab; print(test_ab.exercise_random())'
```

`test_ab.simulate(kind="B", size="4", i=24, split="P", case="ordinary")` 返回臂字典、模拟题和扣除复用后的实际计数。`ab.validate(arms, row, i, kind, size)` 复验匿名字段、轮次、终局、干预分岔和计量，并返回去重的生成用量。固定随机检查覆盖 360 组合成路径、1,440 臂，9,007 个逻辑请求、8,219 次模拟引擎调用。这里的 token 为模拟占位，不能外推真实成本。测试未调用模型，未验证目标机 SGLang 与 xgrammar 后端的实际约束效果。
