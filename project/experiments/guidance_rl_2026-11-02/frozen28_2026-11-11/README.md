# frozen28_2026-11-11

固定规则库这一组训练（28 步，规则库为第一轮修好的 20 条，全程不改）的冻结代码和配置，2026-11-11 为交给外部同学运行而建。

- `code_v4/`：`adaptive28_2026-11-04/code_v4` 在 2026-11-11 的副本（不含 `outputs/` 和缓存）。
- `training_config.json`、`training_approval.json`：正式运行的配置和校验清单。
- `smoke_config.json`、`smoke_approval.json`：冒烟测试（基线测试加 1 步更新）的配置和校验清单。

注意：两份校验清单是在**容器副本**里生成的，那里的 `control/user_authorization.json` 换成了一份不含聊天原文的交接版，所以清单的指纹和本机目录树对不上，在本机直接运行会被拒绝。要在本机跑这一组，需要用本机的文件重新生成清单。

交接仓库：`git@github.com:YujunZhou/VerifierScientist.git`（私有）。运行说明在仓库的 `handoff/README.md`。
