# G04.3 文字回报

[唯一启动入口与回报细则](../chain/README.md) · [现场状态](../coordination/STATUS.md)

保留第一台输出和所有节点的匿名程序输出。按 PARTIAL、PROBE、CHAIN_DECISION、可选 CHAIN_PILOT、CHAIN_READY、CHAIN_REPORT 的顺序回传首尾和全部编号段。程序自动选择一条路线，已复用的历史探针回报标明 CHAIN_PRIOR。全体退出后若无故障且还缺报告，可用新批的 finish 汇总。

中断时保留已收到的匿名段、CHAIN_INCOMPLETE、相关 GROUP、退出码及匿名 status，停止新领取和追加，不恢复。报告机型、实际节点卡数、起止时间和时区、调度 GPU 小时、失败重试及费用，未知填未知。程序 GPU 小时分列，不重复计入已通过的试跑。禁止传文件、私有路径、其他日志、题目、模型原文、标签或密钥。
