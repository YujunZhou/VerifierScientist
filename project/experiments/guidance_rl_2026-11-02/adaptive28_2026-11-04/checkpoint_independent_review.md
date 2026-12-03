# Checkpoint 独立复查（2026-11-04）

结论：复查后的最终实现已在每步完整发布 latest 后做全局 rolling=2 清理，解决了分段训练重复保留旧 checkpoint 的空间风险。已安装 veRL 在 max_actor_ckpt_to_keep=2 时，不会在写新 checkpoint 前删掉最近一个成功 checkpoint；里程碑硬链接能承受滚动目录删除。当前约353 GiB空闲在代码使用的保守体积估算下可以启动，但真实保存体积和持续日志增长仍需第一步落盘后核对，不能承诺28步一定够盘。

本次只读对照生产代码和已安装 veRL；未训练、未调用API、未修改生产代码、未更改队列。运行了限定的离线验证，27项中26项通过、1项因本地Python缺torchdata环境跳过。

## 1. 真实保存、删除次序

入口 `training.py:RestoringTrainer._save_checkpoint` 先做空间检查，再调用已安装 veRL 的保存逻辑；成功返回后才 `publish_complete_checkpoint`。

已安装 `verl/trainer/ppo/ray_trainer.py` 的 `_save_checkpoint`：先让actor保存，随后写`data.pt`，最后写其自带`latest_checkpointed_iteration.txt`。actor默认保存model、optimizer、extra，async_save=False；实际FSDP管理器逐rank写三类分片，barrier后结束。本项目要求3 ranks的9个分片及data.pt齐全，然后哈希封存。

`verl/utils/checkpoint/checkpoint_manager.py` 中，`ensure_checkpoint_capacity(2)`在保存前最多删掉本manager最老的路径，保留最近成功项。`register_checkpoint`在保存后登记新路径。删除对象是actor目录，旧data.pt/manifest外壳可能保留。删除函数遇到不存在的路径直接continue，且rmtree(ignore_errors=True)，因此本项目发布后全局清理不会让manager的旧路径列表导致下一次删除失败。

每个新的trainer进程都创建空`previous_saved_paths`，load_checkpoint不会注册上段旧路径。旧实现只在段末清理，会保留“上段2份+本段2份”；当前最终实现已经改为：封存→里程碑→原子latest→全局prune keep=2。全局prune只碰checkpoints目录，不碰milestones；当新保存或发布失败时，旧latest保持不变。

## 2. 里程碑与恢复

7/14/21/28先在同一文件系统临时目录硬链接完整树，再原子rename为milestones/global_step_N。权重、optimizer、RNG/scheduler和data.pt保留共享inode；删除滚动目录名称不会删除仍被里程碑引用的数据。manifest另写为里程碑的最终路径，发布后再次核对内容。

latest_complete.json使用临时文件、fsync文件和os.replace更新，指向里程碑或当前滚动checkpoint。这是进程中断下的原子可见性，不等于共享存储发生故障时绝对不丢数据。项目不会用veRL自带的文本latest指针作静默恢复选择。

显式resume允许rolling或milestone目录，必须同时给出artifact及source_attempt，核对模型、训练数据、split、seed、训练配置合同和文件hash。veRL的resume_path接受milestone/global_step_N/actor，并恢复optimizer、RNG/scheduler及data.pt。epoch边界另有项目补丁恢复sampler RNG。

**恢复的边界条件**：若rolling目录里仍有任何高于所选step的路径（包括较新不完整目录），ensure_new_training_range会拒绝。故“可以从milestone恢复”不等于自动回退覆盖后续现场；需要保留、处理冲突现场后显式恢复。step28等于final_step时也不允许作为继续更新起点。

文件存在、非空和hash验证不能证明每个torch序列化文件一定能被反序列化。正常publish在完整save返回后执行，证据较强；但失败后seal_attempt_checkpoints主要是结构与hash检查，不能把它等同真实GPU restore验证。后续应以第一步真实保存/加载的结果确认，而非把这些离线测试称为已跑过GPU恢复。

## 3. 空间估计

读取实际模型两份safetensors合计9,319,828,096 bytes，即8.6798 GiB。项目启动时按6倍估算完整checkpoint：52.0786 GiB。这对应bf16模型大小到fp32模型加两份fp32 Adam状态的代理估计；实际rank分片、冻结参数、dtype和序列化开销可能使结果不同。

| 项目 | 估算 |
|---|---:|
| 本次读取的空闲空间 | 352.70 GiB |
| 单份完整checkpoint代理 | 52.08 GiB |
| 最终实现最多约5份不同checkpoint数据 | 260.39 GiB |
| 检查点空间检查额外要求下一份+1 GiB | 合计约313.47 GiB |
| 相对本次空闲量的余量 | 约39.23 GiB |

全局每步rolling=2修复前，上段残留会使末段可同时存在6份数据；空间检查又在veRL删除最老项之前执行，可能要求7份+1 GiB、约365.55 GiB，从而在353 GiB磁盘上提前停止。最终实现已去掉这个跨段累积问题。以后应使用首个latest_complete.json中的checkpoint_bytes复核；该数字只统计必需的10个文件，不含少量HF配置/分片元数据，也不代表其他实验、cache、rollout日志的未来占用。

## 4. 本次独立验证

执行：`PYTHONPATH=harnessaudit_verl PYTHONDONTWRITEBYTECODE=1 python3 -m unittest guidance_rl.tests.test_training_runtime guidance_rl.tests.test_training_resume -v`。

结果：27项运行，26通过，1项真实torchdata sampler测试因当前Python环境缺该依赖跳过。覆盖每步跨段全局清理、milestone存活、partial/corrupt不替换latest、磁盘不足保留旧latest、显式milestone恢复前拒绝较新rolling、hash/配置身份及失败封存等。未重复宣称GPU保存、加载、backward已经通过。

## 5. GPU容量查询附记

按根代理要求只读调用qstat，五台允许节点返回hc:gpu_card=0；这是当时可调度余量，不能用于证明物理总容量4。进一步qconf -se因工具升级审批等待而被中止，未获得总容量证据。启动时若调度证据确认本job在该节点申请4卡，执行进程确属该job，且节点实际仅有4张符合型号的GPU，可组合确认整机4卡分配；不能用空闲显存或上述gpu_card=0代替归属证明。

## 代码依据

- 项目：`harnessaudit_verl/guidance_rl/training.py`，`core.py:atomic_json`。
- 已安装veRL：`envs/verl08/lib/python3.11/site-packages/verl/trainer/ppo/ray_trainer.py:974`起；`verl/utils/checkpoint/checkpoint_manager.py:134`起；`verl/utils/checkpoint/fsdp_checkpoint_manager.py:138`及`:220`起。
- 默认内容/异步开关：`verl/trainer/config/actor/actor.yaml:124`起；`ppo_trainer.yaml`的del_local_ckpt_after_load=False。

本次复查training.py SHA256：`708ca56ddca71fedc0139c639b886080b726b1f0218c72f306a7c7778aab6672`。
