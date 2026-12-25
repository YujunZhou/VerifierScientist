# 给执行端的交接说明

**研究方私下通知有更新后，再手动拉取。** 计算端不轮询 GitHub。新结果只保存在执行端。双方确定传递方式前，不上传、不外发，也无需另建结果仓库或配置写入凭据。

本轮使用新的规则语言、队列和观测格式。旧版本 RUN 只用对应旧副本恢复。新实验另建 RUN，先核对[自动修订的实际产物](../docs/SCIENTIST.md)和[同目标主比较](../docs/PROTOCOL.md)。

## 第一次运行

先看 [当前状态](STATUS.md)、[版本与评分口径](../docs/HARNESS.md) 和 [历史对照](../results/README.md)，再按 [运行说明](../README.md) 操作。模型和依赖在准备机下载。[两份数据包](../bundles/README.md)随仓库一起下载，不需要额外附件。完整双向实验在初始化前执行 `unset SOURCES HOLDOUT` 和 `export SCOPE=full BUNDLED_HOLDOUT=1`。只需要读取公开仓库的权限。不要改用历史提交中的数据。计算端断开外网，保留本机回环和必要的共享存储访问。

使用独立的准备目录维护 main。记录 `git rev-parse HEAD` 后，从该版本导出一个干净的运行副本。以下示例在已克隆仓库的根目录执行。CODE_ROOT 应为代码仓库和 RUN 之外、由执行者控制的目录。每个版本只需导出一次。

```bash
set -euo pipefail
umask 077
: "${CODE_ROOT:?set a private absolute code directory}"
REV="$(git rev-parse HEAD)"
mkdir -p "$CODE_ROOT"
mkdir "$CODE_ROOT/$REV"
git archive "$REV" | tar -xf - -C "$CODE_ROOT/$REV"
printf '%s\n' "$REV" > "$CODE_ROOT/$REV/REVISION"
```

从 `$CODE_ROOT/$REV` 运行。已在执行的批次保持原始版本和 RUN。若以离线压缩包交接，保留文件名与校验清单，同样不在原目录覆盖解压。

## 为新批次选资源

**一组一次领取整项任务。默认一项训练占同节点 8 张 GPU。** 组内运行一套 veRL 0.8.0、Ray、SGLang 和 FSDP2，使用原生 GRPO 对 Router 做全参更新。前 4 张卡给 Actor、参考模型和策略采样，后 4 张卡独立做冻结推理。每个 SGLang 副本采用 TP1。不要逐卡启动实验。

执行同学或本地 Agent 根据实机条件完成以下检查。

1. 确认每台节点的可用卡、CPU、显存、共享内存、缓存目录、临时盘和快照空间。只暴露已分配的卡。多节点先验证共享锁和时钟。每个节点可以启动一个或多个完整组，余卡闲置。
2. 初始化时指定 `MAX_JOBS` 为整个批次可同时领取的任务数，`GPU_HOURS` 使用合计卡时。默认 `GPUS_PER_JOB=8`、`ACTOR_GPUS=4`。每步 192 条响应须能被 Actor 数整除。至少 2 张训练卡并至少留 1 张冻结卡。启动时 `CPUS_PER_JOB` 默认 24，按节点分配给每组本地 Ray，另给冻结服务留出 CPU。
3. 先检查训练预检和首段实耗。记录每组的训练速度、冻结等待、内存峰值和磁盘增长。根据瓶颈可在独立试跑中比较 6+2 或 2+6。组大小和分工在同一批次固定。需要换配置时先核对剩余总预算，另开新目录。详细步骤见 [队列说明](../docs/DISPATCH.md)。

恢复时检查代码版本、`campaign.json` 和 `bash run.sh status`。使用原始 `RUN`、相同组大小和分工，从已验收的完整分布式快照续跑。暂停后若进程已退出，执行 `bash run.sh resume` 后再执行 `bash run.sh start`。原单卡批次只能使用对应旧版本。不要迁移其队列、检查点或缓存来初始化新批次。

## 先导结束后无需等回复

1. 保持默认 `SCOPE=full`，一次初始化。在第一个方向完成标定后读 `$RUN/outbox/PILOT.md`。将两方向的触发位置、B、N、h、冷却期、可挑战次数和优先臂写入本地记录。若只做测试批次才用 `SCOPE=pilot`，它不会升级为正式批次。
2. 对照[分流表](../docs/PROTOCOL.md)核对。通过的方向各跑五个正式种子。观察哪个臂先领任务，确认 Open、Enhanced、Five、Single、Static 都在计划内。配置决定有无扩展臂。某一方向因无机会或证据不足停止时，保留原因并继续独立工作。没有通过不能私自放宽门槛。
3. 查看 `DECISIONS.md` 和各 complete 卡片。核对首次决策是否共享、候选不足是否继续、拒绝后是否冷却、回退是否重算。记录卡时、磁盘、实际尝试数和有效采用次数。若没有二次采用，不能宣称观察到了多轮修订收益。
4. 双向均有锁定或停止结论后，统一核对 seal。禁止靠查看未解封评测决定接下来跑什么。未启用任何终评输入时只完成来源确认。检查 `release`、`incomplete`、失败及跳过，再运行[报告检查](../docs/SYNC.md)。待传递方式确定前只保存在执行端。

## 收到私下更新通知后

在独立准备目录的 main 分支手动执行。首次部署直接按首页克隆即可。若研究方指定提交号，先核实拉取结果与通知一致。

```bash
git status --short --branch
git pull --ff-only origin main
git rev-parse HEAD
cat coordination/STATUS.md
```

如果已有本地修改或分叉，先保留现场，另用干净的准备目录。不要强制覆盖。若唯一代码目录正在服务现有批次，另开目录读取更新。新的文档不改变已启动实验的奖励、阈值和题单。涉及程序或科学设置的变更用新批次目录。

## 没有新消息时

按已批准的资源上限继续执行主线、分支和备用队列。状态查看、暂停、恢复、调序、取消都在执行端本地进行。报告由运行器生成。只做 [本地检查](../docs/SYNC.md)。传递方式由双方另行沟通，等待沟通期间不用暂停队列。
