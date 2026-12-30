# G07 并行批次文字回传

[执行首页](../README.md) · [自动分支](../parallel7/README.md)

## 计算端

1. 一切回传都是匿名文字。节点全部退出后，在同一个快照、同一 P7_OUT 下用 `set -o pipefail`，执行 `bash parallel7/run.sh collect | bash parallel7/run.sh check`。有 P7_CHECKED 后发送 P7_REPORT.txt 的整个 ASCII 段。可按行分消息。保留所有 KEY 行、负号、前导零和 P7_END 摘要。不要重排、换算、合并或以图片替代。另附 P7_CHECKED、调度占用和节点启动失败数量。消息遗失只需再读同一文件。
2. 已有节点准备失败且尚未领取时，其他节点能继续。不要手工重新领取或启动第二个批次。若全部启动失败、出现 P7_HALTED、没有完整结案或节点失联，保留现场。所有节点已退出后执行 `bash parallel7/run.sh status`，回传 P7_STATUS、P7_WAVE、P7_FAIL、P7_HALTED、P7_NODE 或 P7_STOP 等匿名行和退出码。
3. 若存在技术中止，等全部退出后可执行 `bash parallel7/run.sh partial | bash parallel7/run.sh check`。只在出现 `P7_CHECKED ... partial` 时回 P7_PARTIAL.txt。它仅含已封存的整轮，部分节点可能缺少最后一次模型校验，整份只作技术诊断。不完整波耗费包含在节点时间内，未列入有效观察。缺失节点回执或没有可核验整轮时停止，注明无法汇总。禁止宽松重算。
4. 不发送轨迹、命令行原始异常、工具参数、模型输出、数据、标签、文件、标识、路径或凭据。不推送到 GitHub。旧版单机已经运行的，单独按旧版回传。

## 研究端

在相同提交下以 `bash parallel7/run.sh check < receipt.txt` 验证单个完整文字段。摘要检查传输，不能独立认证实际运行。

- P7_BEGIN 依次为代码摘要、模式、状态、原因、登记容量、收到的节点回执数、总秒数、节点秒数折算的千分之一 GPU 小时、完整阶段的记录数。每个常规记录是一个终局位置，每个科学家记录是一次提案实验，含 24 次请求。COST 列出阶段内记录、秒数、参与节点、Router 及 Worker 生成尝试、输入输出 token、截断和异常。科学家调用放 Router 列，异常为其格式等失败次数。服务自检不在 token 内。调度占用另列，不和节点计量相加。
- CTRL 每行一个组。模型组合先 Router 后 Worker，波 0 和 1 每波各四流。合并列严格按表头字母顺序逐项展开。D M R K A U 的 S、H 均为终局位数，分母 n。d00 至 d11 为 R 减 D 的计数，每状态分母 n/4。MminusD 同理。saved 和 lost 为 A 相对 U 的挽回和损失，pos 和 neg 为净变化为正、负的工作流数。auto、autoS 是 01 的 D 触发服务及同时合格数，uptake 为 D 在 01 与 00 发生核验的计数差。tokens 为策略下输入和输出总和。末尾四个 D 数为分状态合格数，成组 DR 各两列均为发生过该事件的位数。复用位计入策略比较，不重复计入阶段消耗。
- HA 每个模型组合和分层分开。start 含，stop 不含。题内均值、母题内等权、最后母题等权。C、Y、B、WB、delegated 各按 D M R K 四列，均乘千取整，缺失为 -1。T 的 B、WB 必为 -1。Yfamilies、Ytasks 给出有效覆盖。正负母题数比较 R 或 K 对 D 的 C。
- SCI 比较八次提案在同一批 4 个目标工作流 × 4 状态 × 4 流上的 S，总计 512 个策略取值，复用配对终局。changed 是 rev 对 review 改判的状态次数，分母 128，saved、lost 是对应的实际挽回和损失。counter、tested 为源端中四工作流反例和有效预测数。ok 为每法在目标上通过格式检查且可用的工作流次数，分母各 32。统计包括回退到 D 的结果。
- MASK 只在 full 中返回 44 受控主线的配对记录。每字段 16 个十六进制字符，依次为 00、01、10、11，每状态按 D M R K。低位起对应四条流。一位表示是否发生过该事件。具体定义见[受控环境](../g07/README.md)。side 无重复记录。
