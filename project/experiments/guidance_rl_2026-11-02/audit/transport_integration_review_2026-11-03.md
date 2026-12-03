# veRL 最终回答与轨迹身份传输：真实 CPU 集成检查

结论：Claude review 第 8 项所指出的“尚未验证 extra_fields 到 extra_info 的真实路径”已补充实证。当前安装的 veRL 0.8 上，五项集成测试全部通过；八条同任务并发轨迹没有串线。不需要修改 `guidance_rl/agent_loop.py`。这不是完整 GPU 训练通过的声明。

实测输出：`audit/transport_cpu.log`，`Ran 5 tests in 1.729s / OK`，子进程退出码 0。测试文件：`harnessaudit_verl/guidance_rl/tests/test_agent_transport.py`。

## 实际经过的组件

1. 本地 Qwen3.5-4B 的真实 tokenizer/chat template。
2. `GuidanceToolAgentLoop` 的真实继承状态机：`ToolAgentLoop.run`，实际工具解析、create/execute/release 和最终轮 token 提取。
3. 真正的 `HarnessAuditToolV09.execute`，负责写入 `ha_request_id`。只把父类 v08 的外部工具执行换成本地固定返回，避免调用 API 或任务环境。
4. 已安装 `AgentLoopWorker._agent_loop_postprocess`、`_compute_score`、TensorDict、DataProto、pickle 序列化往返。
5. 真正的 `NaiveRewardManager.run_single`，由它完成 `tool_extra_fields` → `extra_info` 合并，然后调用一个断言式探针 reward。
6. 真正的 `AgentLoopWorker._postprocess`，检查最后输出的 `rm_scores` 张量和非张量字段仍然对应各自轨迹。

没有手工构造 reward 的 `extra_info`。替代边界只有模型生成器、外部工具执行、Ray RPC 调度和最终科学评分函数。没有启动 Ray 集群、加载模型权重、运行 GPU、调用付费 API 或调整排队作业。因此该测试证明已安装组件之间的字段传输，不能替代分布式 Ray/GPU 首步 smoke，也不证明科学奖励的数值正确性。

## 覆盖的断言

| 场景 | 验证内容 |
|---|---|
| 同一任务八条并发工具轨迹 | 八个 request ID 唯一；v09 的 ID、agent loop 的 ID、模型请求 ID 一致；每条最终回答及 reward 张量对应正确 |
| 工具观察和思考文本 | 展平后的 solution_str 确实含工具诱导文本，但 guidance_final.text 只有最后助手回答，没有观察或思考内容 |
| 无工具回答 | guidance_final 和 guidance_rollout_id 完整；不伪造 ha_request_id |
| prompt 预开 think | 已生成的思考内容被剥离，最终可见答案保留 |
| 轮次限制 | 带工具调用的终止轮被标为 tool_call、答案为空；不会执行被限制的工具 |
| 长度限制 | 状态为 length，保留该轮实际生成的可见部分 |

八条工具轨迹合并后还再次对 DataProto 做序列化往返，检查结果不变。测试本身共五个 unittest test method，第一项包含八条轨迹及多类断言。

## 代码证据与适用条件

安装路径均相对于项目根：

- `envs/verl08/lib/python3.11/site-packages/verl/trainer/ppo/ray_trainer.py:940`：没有 reward model 时启用 agent reward loop，并把 reward worker handle 传入 agent loop manager。
- `envs/verl08/lib/python3.11/site-packages/verl/experimental/agent_loop/agent_loop.py:839`：真实 `_compute_score`；`:885` 附近把 output.extra_fields 放进 tool_extra_fields。
- `envs/verl08/lib/python3.11/site-packages/verl/experimental/reward_loop/reward_manager/naive.py:46`：真实合并 extra_info 与 tool_extra_fields。
- `harnessaudit_verl/ha_verl/tool_v09.py:29`：真实 request ID 注入。
- `harnessaudit_verl/guidance_rl/tests/test_agent_transport.py:122`：八并发整链路检查；`:169` 开始五项测试入口。

本结论针对当前无 reward model、streaming reward 路径。如果以后改为不开启 agent reward loop 的路径，必须重新验证；本次未宣称那个分支也兼容。

## 可复现命令

从项目根执行（CPU，无网络）：

```bash
env PYTHONDONTWRITEBYTECODE=1 RUN_VERL_TRANSPORT=1 \
  PYTHONPATH=/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages:/groups/xzhang33/tguo2taicheng/harnessaudit_verl \
  VERL_ROOT=/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages \
  /groups/xzhang33/tguo2taicheng/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11 \
  -u -B harnessaudit_verl/guidance_rl/tests/test_agent_transport.py
```

默认普通 unittest discovery 会明确跳过这个重依赖测试；必须设置 RUN_VERL_TRANSPORT=1 才算执行。没有安装 pytest；最终测试只依赖 unittest 和真实训练环境。

登录节点受限工具子进程存在 asyncio 线程回调唤醒等待：独立标准库 `asyncio.to_thread(lambda: 3)` 也打印结果后等在 executor shutdown。因此 CPU 测试入口提供五十毫秒定时心跳，并在关闭线程池期间保留心跳；没有替换 veRL 的 async 操作和线程 executor。正式环境仍应通过已分配节点的同一 CPU 入口再验一次，排除部署解释器差异。所有真实状态机和奖励后处理调用另设二十秒超时。

## 本次版本指纹

| 文件 | SHA-256 |
|---|---|
| guidance_rl/agent_loop.py | `8c1a2daf93b28083424288f26ef0cb6f43ae6fe32463ef2cf47c565aca99cc08` |
| tests/test_agent_transport.py | `abef53e9f73ba62b59f1e2eb142ac04aa2ed38e8e331fb590da0d1924fd7c17d` |
| installed agent_loop.py | `9bcbc04a190ac809baf5225aaf2c98107cc91b6e3996cf46d99387d7050dd195` |
| installed reward_manager/naive.py | `85a7a6872e2c9684c1252393755c8fe39d8fdf9393608c98cacd025821ba1d51` |

本次只新增测试与 transport 审计文件；未修改生产 agent_loop、奖励、训练、审批或队列。
