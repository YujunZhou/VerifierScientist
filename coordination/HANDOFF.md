# G04.4　一次交接操作

先读[当前状态](STATUS.md)。本次只向计算端派发一次，途中按程序继续。下列命令从新的仓库根目录执行。执行端负责调度、节点和日志。程序不会联络调度器或外部服务。

## 1　核对旧批、软件与目录

1. 查现场调度记录。若本次已经启动，沿用本次变量，按第 4 节查状态。G04.2 和 G04.3 旧目录只读。仅上一批已退出时做只读附项。
2. 在独立目录检出作者给的完整提交。对照 `git rev-parse HEAD` 和干净工作树。无 Git 的执行端按[准备机说明](../docs/PREPARATION.md)导出同一提交并带 REVISION。使用既有 Python 3.11、锁定 4B/9B、同一分词器与上次作业身份。复用已核验的[跨机共享盘](../docs/DISPATCH.md)。每台都是八卡整机，显式设置调度器分配的 CUDA_VISIBLE_DEVICES，避免重复绑定。
3. 全部节点共享相同代码、权重、绝对路径、环境和本次编号。以下只在提交端初始化一次，将值原样传给各节点。新目录启动前必须不存在，不能嵌套在代码、权重、旧批或其他批次中。日志放独立目录，不能先创建 WAVE_OUT。模型父目录下沿用原两份型号目录。

```bash
set -euo pipefail
umask 077
unset SOURCE_OUT OUT PRIOR_PROBE
export MODELS=/absolute/path/to/models
export CHAIN_OUT=/absolute/path/to/old-g043-parent
export NODES=10
WAVE_ID="$(python -c 'import secrets; print(secrets.token_hex(12))')"
export WAVE_ID
export WAVE_OUT="/absolute/new-parent/g044-$WAVE_ID"
bash wave/run.sh test
```

替换路径，NODES 按实际可用整机填 1–10，包含首台。CHAIN_OUT 是含 READY.json、plain、core 的 G04.3 父目录。旧目录不可用则不设 CHAIN_OUT。记录本次编号和路径供本地恢复，勿发给研究端。test 是无模型的 CPU 自检，只执行一次，任何失败先停止。

## 2　首台节点

在第一台已获分配的 8×H200 上执行。旧核账随本任务附带，若已有同版 EXTRA43 完整段就跳过。不为旧批额外调度，旧批读取受阻也不影响新实验。

```bash
set -euo pipefail
umask 077
if [[ -n "${CHAIN_OUT:-}" ]]; then
    bash wave/run.sh extra || echo EXTRA43_SKIPPED
else
    echo EXTRA43_SKIPPED
fi
bash wave/run.sh first
```

第一个命令核对旧版、回执和摘要。只有它可在本次单独跳过。first 初始化、发布就绪记录并自动作为 0 号工作，不重复运行。

## 3　及时并行与自动续跑

- **看到 `WAVE_READY screen N 批号` 立即加入其他 N−1 台，不等 first 退出。** 用现场调度方式给每台传入第一节已有变量，另设不同整数 INDEX 为 1 至 N−1。每台只启动一次下方命令。N=1 时不加节点。缺少整机时已启动节点也能完成。
- 领取、写回、对账、选择下一阶段均由程序完成。首轮共有 96 个领取单元。阶段末尾每台写回执、关服务、释放阶段锁。最后一台完成全批检查，程序自动切换后续阶段。所有仍在运行的入口会自动跟进。后续 WAVE_READY 无须重启已在运行的编号。
- 若某台结束本阶段工作、等待其他节点超过 180 秒，会打印 `WAVE_RELEASE 阶段 编号` 并退出。及时释放整机。只有看到**新阶段** WAVE_READY、该编号已正常退出且仍有未领取工作时，才可在同一批次重新补入该空闲非零编号。不要重复 first 或启动第二个 0 号。不补入也可继续。不需要联系作者等回复。
- 如作者中途发来暂停指令，停止追加，保留已落盘资料。在正常流程中不按观察到的分数手动换臂，不改 WAVE_ID、NODES、模型、代码、输入或长度预算。

```bash
bash wave/run.sh node "$INDEX"
```

## 4　收尾与故障

```bash
bash wave/run.sh status
# 所有节点退出且已正常完成，仅在需要复印或补全匿名段时执行
bash wave/run.sh finish
```

- 各阶段从 WAVE_BEGIN 到 WAVE_END 的原段可能在不同节点。只有全链复核后出现 WAVE_DONE 才算完整。finish 重新验证并按顺序打印全链，不推理。已有完整文字就直接回报。
- 任何 PAUSE、halt、缺回执、节点失败、异常校验或 WAVE_INCOMPLETE 都停止追加，保留现场，按[匿名文字格式](../docs/SYNC.md)回报。不要解除暂停、删除任何文件、另建批重试或恢复旧批。
- 极窄例外仅处理阶段交接时调度器中断。在全部入口已退出、当前阶段所有块和回执齐全、没有技术错误或暂停、尚未发布下一阶段决策时，可在原环境一台八卡运行一次 `bash wave/run.sh transition`。程序先验证全阶段，在未领取的空子队列上完成交接，随后接任 0 号。失败即停。此命令无法重做任何块。
