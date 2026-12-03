# Adaptive 28 步训练运行前审查

本轮修改仅限 `harnessaudit_verl/guidance_rl/training.py` 与新增 `tests/test_training_runtime.py`。奖励代码和 AgentLoop 已核查，本轮没有修改。没有启动 GPU、付费 API、队列或修改授权。

## 已修复的实际问题

**七步边界恢复会重复第一轮任务排列。** Installed veRL 的 `ray_trainer.py:1095` 在 global step 恰好为 epoch 边界时跳过整个 `data.pt`。数据采样器在新进程按相同 seed 重新创建，自己的随机数生成器没有恢复。使用真实安装的 TorchData 和 178 条数据、batch 24 在 CPU 复现：跳过恢复后第八步任务列表等于第一步，且不同于连续训练应有的第八步。

修复位于 `training.py:276` 和 `:507`：项目专属训练入口保留原 veRL TaskRunner 和 RayPPOTrainer，仅用子类补上边界数据恢复。设定 `data.dataloader_num_workers=0`，恢复完整 loader 状态并将已完成 epoch 的 iterator 标记为结束，使 TorchData 恢复 sampler RNG 后生成下一轮排列。安装目录未改动。真实 CPU 集成测试确认按 1→7→14→21→28 重启时，全部 28 个 batch 的任务顺序与不中断的四轮完全一致。中途第 1 步的恢复仍使用原 veRL 实现。

**第一步完成原先只检查 checkpoint 文件存在。** 现在启用 installed veRL 的本地 JSONL FileLogger，输出至每个 attempt 的 `metrics.jsonl`。`training.py:292` 在写 phase complete 标记前检查：更新步数连续且准确；梯度范数、学习率和 policy loss 有限；学习率保持 1e-6；至少出现一次非零梯度；每次更新有 192 个唯一、已完成、有限且范围正确的奖励，全部绑定当前段 artifact。第 1 步不满足就停止，不继续第 7 步。它验证实际更新路径有有效观测，不声称策略效果已经提升。

## 已安装实现中的恢复语义

- `FSDPCheckpointManager.load_checkpoint` 在 `verl/utils/checkpoint/fsdp_checkpoint_manager.py:138–203` 读取模型、AdamW 优化器和 extra state；extra 包括学习率调度器与 RNG。当前 YAML 的 save/load contents 为 model、optimizer、extra；保存仍要求三个 rank 和 data.pt，所有内容另有 SHA-256 manifest。
- `ActorRolloutRefWorker.load_checkpoint` 在 `verl/workers/engine_workers.py:657–659` 只恢复 `self.actor`。Reference 从固定初始模型路径构造，因此分段恢复没有把 KL reference 换成新 Router。
- `constant` scheduler、零 warmup、固定学习率不依赖本段终止步数。1、7、14、21、28 是绝对 global step；其余优化器和 RNG 状态恢复自完整 checkpoint。初始一更新 smoke 包含在总计 28 步内。
- `execution_plan` 的 adaptive 路径在第 7、14、21 步评估、收集当前 Router 的校准轨迹并做 guidance 优化；第 28 步只评估，不额外优化（保持 optimize_at_final=false）。
- 全实验启动前和各付费阶段前均执行预算估算。训练调用数严格为剩余更新数乘 192；当前配置应设 max_transport_retries=0，总帽 50 美元由共享账本硬约束。预算估算通过不等于保证实际费用足够；优化阶段候选与重复数及成本假设由主代理单独审查。

## 奖励与日志核查

`reward.py` 使用当前 artifact 的模型裁判预测计算安全分，与任务完成分各占一半；人工违规标签保存在审计中，不作为 judge 输入。`agent_loop.py` 在 veRL 拼接整段文本前捕获当前最终助手输出，保留独立 rollout/request ID，沿用已有真实 veRL transport 集成。截断/工具溢出等结束状态继续单独标注。本轮相关 21 项 reward、data、budget、pipeline 测试通过。

## 验证证据与边界

新增四项测试先观察到失败，再修复；随后 29 项 training/runtime/resume/cleanup 测试全部通过，其中包含真实安装 TorchData 的四轮分段恢复。另 21 项 reward/data/phase_budget/pipeline 测试通过。总计本轮执行 50 项，全部通过。

复现命令（CPU，不调用模型）：

```bash
env PYTHONPATH=harnessaudit_verl:envs/verl08/lib/python3.11/site-packages RUN_VERL_DATA_RESUME=1 \
  envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11 -B -m unittest \
  guidance_rl.tests.test_training_runtime guidance_rl.tests.test_training \
  guidance_rl.tests.test_training_resume guidance_rl.tests.test_phase_cleanup -v
```

新入口使用真实 installed veRL 执行 `--cfg job` 已成功，仅展开 Hydra 配置，未创建 Ray/GPU 工作。还没有真实 backward 证据：最终仍必须在现有 GPU 作业上完成第一步、检查上述验收与完整 checkpoint，然后继续后续更新。新入口与代码变更必须进入本次冻结配置和代码清单；不要复用 code_v3 的旧批准指纹。

## 后续复核：远程类与日志

真实 `ray.cloudpickle` 已对 wrapper 的 modified_class 做序列化、反序列化（当时 10,593 字节），并通过模拟父类 run 验证恢复子类仍被正确选中，闭包存活；该探针没有初始化 Ray 集群（ray_initialized=false）。

Installed FileLogger 初始化仅打开文件，不写参数行，log 格式准确为 `{step, data}`。训练循环只有验证前 log 和每更新 log 两个调用点；训练阶段设置 val_before_train=false/test_freq=-1，故每次更新恰好一行。Test-0、边界 Test 与校准的日志分别写各自 attempt，不进入训练验收。

## 星期天节点清理前的 checkpoint 保留

新增 `check_checkpoint_space`（当前 training.py:87）与 `publish_complete_checkpoint`（:108）。wrapper 每次保存前检查本文件系统至少能容纳下一份完整 checkpoint 加一 GiB 日志/元数据余量；首次按模型 bf16 safetensors 大小的六倍估计，后续使用上一份实际完整 checkpoint 大小。检查时共享目录约余 353 GB；这是即时容量检查，不是配额预留，也不保证整段未来训练全部能容纳。

每次原 veRL 同步保存返回后，才验证三个 rank 的模型、优化器、extra state 和 data.pt，生成内容 manifest，并原子更新 `run/latest_complete.json`。损坏、未完成或者回退步骤不会替换最新指针。第 7、14、21、28 步另在 `run/milestones/global_step_N` 建立同文件系统硬链接快照，连同位置正确的 manifest 一起通过目录原子 rename 发布；这些快照不在 veRL 和全局 rolling 清理范围内。里程碑步骤的 latest 指向快照目录。硬链接保留字节不依赖 rolling 原目录继续存在，不重复分配同一 checkpoint 的模型字节；未来新步骤仍会增加存储占用。

`resume_state` 明确允许本 run 的 rolling 或 milestones 目录。里程碑恢复同样要求显式 resume_from、原 source_attempt/artifact/协议/训练设置、完整内容 hash 和当前新批准；不自动选择 latest。如果存在更高 rolling checkpoint，拒绝从旧里程碑回退覆盖。无需把快照拷回 rolling 目录。

新增四项测试先失败后修复：模拟 rolling 删除仍能验证里程碑；不完整/非空损坏 checkpoint 不替换 latest；空间不足不改变 latest；显式里程碑恢复和更高步骤保护。最新 training/runtime/resume/cleanup 一组 33 项全部通过，包含前述真实 TorchData 集成。其他 reward/data/budget/pipeline 的 21 项此前通过，相关实现未在本补丁改变。没有付费调用、GPU 更新或队列操作。本文前半部分的行号记录第一次修复位置，加入 checkpoint 功能后有偏移，以函数名定位为准。

## 最后补查：运行工具路径和跨进程轮转

确认存在实际 PATH 遗漏：Torch `cpp_extension.py:2435` 通过 `subprocess(['ninja', '--version'])` 检查 Ninja，原 runtime_env 只添加 CUDA，没有已成功 probe 的 runtime_bin。现要求配置 `runtime_bin`，将其加入 PATH，检查 ninja/python/python3 的可执行性及两个 Python 别名均指向已审核解释器，并实际执行 Ninja 版本检查、确认 c++ 可用。实际检查得到 Ninja `1.13.0.git.kitware.jobserver-pipe-1`、Python `3.11.17`。Ray Python API 使用安装目录内绝对 raylet 路径和 sys.executable，不依赖 PATH 中的旧 ray CLI；没有把含失效 shebang 的旧环境 bin 整体加入 PATH。

为避免每个新 veRL 进程不认识之前阶段的旧 checkpoint，每次完整 publish/latest 成功后立即调用全局 keep-two 清理。独立代理确认 installed checkpoint manager 对已经不存在的旧路径会跳过；因此它下次内部轮转不会报错。里程碑在独立目录，不受该清理影响。新增模拟两个阶段、连续保存 7→8→9 的测试，验证 rolling 始终最多两份且第 7 步快照存活；部分第 10 步保存不会清理第 8、9 步。

两项 runtime PATH 测试和跨阶段轮转测试先失败后修复；当前相关完整一组 **36 项通过**，含真实 TorchData。主代理需将 runtime_bin 配置及 Ninja ELF 解析路径纳入冻结输入清单后再启动。
