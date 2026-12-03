# 四 GPU allocation 启动器独立复核

2026-11-04。仅静态读源码和执行纯函数单元测试；未执行 `main()`、nvidia-smi、API、GPU 训练或队列操作。

## 当前结论

当前 `launch_in_allocation.py` 的设备选择逻辑通过独立复核，六项单元测试通过。本轮发现并复现的一个问题已由根代理修正：原逻辑会把显式空 `CUDA_VISIBLE_DEVICES` 扩展为四张卡；修正后只有变量不存在才允许 fallback，显式空字符串/空白均拒绝，回归测试覆盖。

后续修订不再依赖未取得的 qconf capacity 文件。实际 qstat 请求已记录四卡；当前 job/PE 单主机上下文加 nvidia-smi 实际物理总数恰好四卡，在本次直接 SGE 主机执行、无容器设备遮蔽的条件下，足以确认该四卡请求覆盖全部物理 GPU。最终 manager bundle 的离线连接与指纹已核对通过；真实 GPU 库存及运行状态仍由启动器在节点上核对。

## 已核实的拒绝与接受条件

- JOB_ID 必须与授权中的 1680587 相符；必须 PE=smp、NSLOTS=16。
- 本机 fqdn 必须出现在已保存真实 scheduler request 的 hard_queue_list 中；PE_HOSTFILE 只能有一个同主机、16 slots 的条目。异主机、多节点、8 slots 和未允许主机均拒绝。
- 实际 nvidia-smi 输出必须恰好四条、index 集合为 0/1/2/3、四个不同 UUID；型号只允许 A100/H100。八卡、重复卡或其他型号拒绝。
- 已存在 CVD 必须恰好列全四个 index 或四个 UUID，保留调度器顺序；两卡、非法索引、重复索引以及显式空值拒绝。仅 CVD 缺失时，在上述完整分配证明成立后设置 0,1,2,3。
- 没有使用空闲显存推断归属。成功绑定保存实际 job/host/PE/UUID/CVD 证据，再 exec 配置内 Python 调用受审核 cli run。
- 已有 `scheduler_request.txt` 显示 job 1680587 请求 gpu_card=4、h_rt=259200、smp 16，仅五台允许的 A100/H100 主机；user_authorization.json 与该 job 相符。独立执行源码中的正则/资源解析，实际准确读出 job、两项资源及五主机；其校验不是仅搜索出现数字 1680587 的宽松字符串匹配。

## 最终 bundle 只读核对

已读取实际 `READY.draft.json`、`manager_config.json`、`manager_approval.json`、全局队列的 `010_adaptive28.json` 及 `task_010_approval.json`，并执行只读验证：

1. READY 的 config/approval 两个 SHA256 正确；job 为 1680587。manager 的 startup_stage 为 allocation_supervisor，`require_approval` 验证通过。
2. 实际 010 task 的 operation=train，approval job=1680587；重新计算 `task_fingerprint` 与 approval 相同。
3. task argv 指向本轮 `launch_in_allocation.py`，传入本轮 training_config.json 与 training_approval.json，使用 code_v4。链路确为 queue_bootstrap → allocation_supervisor → 010 task → launcher → cli run，没有 bootstrap 直接训练绕过。
4. task input_files 包含 scheduler request、授权、launcher、真实训练配置及 approval、queue_bootstrap 和 queue_entry，均纳入任务指纹；超时为 255600 秒（71 小时），小于 72 小时分配。
5. 仅在测试进程临时设置 JOB_ID，真实 `require_task_approval` 对 1680587 通过；空 JOB_ID、旧 1675549 以及异 job 1680588 均拒绝。未调用 execute_task 或启动子进程。

本核对没有发布 READY，也没有执行 manager/launcher 的实际主程序。配置或代码后续变化需要重新计算相应指纹。

qconf 查询没有取得成功证据；本报告不声称已知其配置总容量，也没有把 `hc:gpu_card=0` 剩余资源量当作总容量。若将来改为容器或其他会隐藏物理设备的上下文，需要重新评估“实际库存四卡”的前提。

以上为离线安全性与运行连接审查，不证明实际主机已分配、GPU 可正常训练或科研实验一定完成。未发现修复后的纯函数存在其他 Critical 问题。
