# G04.3 一次交接

先核对[状态](STATUS.md)，再按[唯一执行说明](../chain/README.md)操作。现场 Agent 直接处理分支衔接与资源申请。旧批不得启动或修改。

准备机另用干净副本。没有作业使用的新副本可手动 `git pull --ff-only`，再检出派单指定的完整 SHA 并核对 `git rev-parse HEAD`。离线节点使用[全量快照及 REVISION](../docs/PREPARATION.md)。

先 test，再仅一台八卡执行 first。看到 CHAIN_READY 后立即在其余节点按序号各启动一次 node。不要等 first 结束，不重复开 0 号。最后按[文字回报](../docs/SYNC.md)发送。
