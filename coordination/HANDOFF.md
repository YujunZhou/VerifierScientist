# G05.1 一次派单

按[状态](STATUS.md)确认版本与当前放行范围。入口继承 G04.4 的队列和部分 `WAVE_*` 状态名，环境变量改为 `G05_*`。不访问旧结果目录，不需要 G04.4 的块或检查点。只从新的仓库根目录运行。

## 准备和登记

1. 在已有调度记录中查是否已经启动此提交。若已启动，不创建新编号，直接复用登记好的路径、编号、模型目录与节点数检查状态。正式输出目录及全部上级目录均不得在旧批、仓库或模型目录内。
2. 在准备机核对完整提交、干净工作树及 [Python 3.11、两档权重和离线快照](../docs/PREPARATION.md)。可无 Git 加 REVISION。由调度方确认同一绝对路径和运行身份，在独立的私有日志目录存放 stdout 与调度记录。只需本机推理服务，不需要 API 或另传数据包。
3. 新任务只初始化一次下列变量，记录并原样传给所有节点。替换两个示意路径。父目录必须为受控私有空间，不能提前创建 G05_OUT。第二台只有在通过[跨机共享检查](../docs/DISPATCH.md)后才用。单台即可完整跑完。

```bash
set -euo pipefail
umask 077
unset SOURCE_OUT OUT PRIOR_PROBE CHAIN_OUT WAVE_OUT WAVE_ID
export MODELS=/absolute/path/to/models
export NODES=1
G05_ID="$(python -c 'import secrets; print(secrets.token_hex(12))')"
export G05_ID
export G05_OUT="/private/shared/results/g05-$G05_ID"
bash g05/run.sh test
bash g05/run.sh preflight
```

test 做 CPU 回归和任务清单检查。preflight 在正式推理环境核对来源包摘要和成员、依赖版本与模型摘要，不创建批次或启动模型。两项各做一次。有异常先停。无可用 CPU 登录环境时，可在首台分配内先自检。不要为状态查询单独占一台机器。若需要第二台，初始化时就设 NODES=2，后面不改。

## 八卡计算端

首台必须显式设置调度器分给本机的八个不同 CUDA_VISIBLE_DEVICES，并继承上述变量。在仓库根运行一次，进程也负责 0 号节点，无须再启 node 0。

```bash
bash g05/run.sh first
```

NODES=2 时在日志出现 `WAVE_READY screen 2` 后，在同批第二台八卡运行以下命令。未及时加入也不影响首台收尾。各机每个阶段最多启动一次。任何阶段没有未领块时，不另加机器。

```bash
bash g05/run.sh node 1
```

同一节点内 6 个 4B、2 个 9B TP1 推理副本，共 8 个并行领取线程。双结束符、XGrammar、权重、分词器按上批校验。阶段释放时写回执。最后持锁节点检查全批并决定下一步。仍在运行的节点自动跟随。出现 WAVE_RELEASE 允许该机退出，其他节点继续。不要在看到 READY 后重复提交同一节点。主机实例退出、故障、PAUSE 或中断一律保留原目录，不另开新批补跑。

## 收尾

在记录好的同一环境只读查询。完成后如需重新取得完整匿名文字，用 finish 重新核对全部回执并打印。无推理。

```bash
bash g05/run.sh status
bash g05/run.sh finish
```

尚未完成只查 status。仅 WAVE_DONE 加上全节点退出且没有失败才算完成。按[同步规则](../docs/SYNC.md)回报。若现场要求中断则停止增加新节点，保留现有记录，按现场流程安全暂停。不要触碰旧实验、尝试 transition、手工补齐缺回执或放松一致性检查。
