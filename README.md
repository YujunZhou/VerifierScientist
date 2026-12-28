# VerifierScientist · G05.1

**本次只运行三组冻结诊断。** 以 9B Router 指挥冻结的 4B Worker，检验同一状态换一个自然动作，是否可能在保留同一笔业务时改变严重事件。8 个独立采样根来自两道开发题，最多 12 个决策位置、48 个逻辑终局位。两题不能当作 48 个独立任务。

[当前状态](coordination/STATUS.md) · [给计算端的步骤](coordination/HANDOFF.md) · [实验和停止条件](g05/README.md) · [匿名文字回报](docs/SYNC.md) · [环境与模型](docs/PREPARATION.md) · [资源](docs/DISPATCH.md)

入口是 `bash g05/run.sh`。复用原有来源包和离线环境。仅金融和日常生活 Train-R，模型均冻结。整机 8 卡，默认一台，可配两台。完成后只回匿名文字。新版文字验收仍有误收，程序锁定 `diagnostic`，禁止追加方法评比、训练、留出或外部评测。

旧实验全部结束。旧模块保留给当前程序复用和复核，忽略旧批的启动说明。不得修改历史输出。
