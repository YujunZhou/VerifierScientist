# G02 + G03 资源分配与共享目录

在[固定版本](PREPARATION.md)上执行[启动步骤](../coordination/HANDOFF.md)。优先 12 台同型号 H100 或 H200，每台分配 8 张，不足时按实际整机数调整。计算端使用显式的 CUDA_VISIBLE_DEVICES，一台机器一个入口进程，每个入口管理 8 个 SGLang TP1 副本。节点之间仅通过共享目录领取任务和汇总。

## 共享盘自检

所有节点使用同一受控账户，保持时钟一致，设置 `umask 077`。OUT 的父目录应支持全局 flock、原子 mkdir、同目录硬链接、文件 fsync 和跨机可见性。检查本地临时盘、共享存储容量、内存、CPU、端口和 inode。测试时另选空目录，不使用正式 OUT。

多机部署前，在同一共享测试目录实测互斥。两台主机上都将 `PROBE` 指向同一未使用的文件。在甲机运行第一段，看到 `held` 后于乙机运行第二段。甲机按回车后，乙机重新运行第二段。预期依次为 `blocked` 和 `acquired`。还要确认甲机退出后乙机能看到甲机最新发布的结果。不能证实时只用单机。

```bash
python -c 'import fcntl, os; f=open(os.environ["PROBE"],"a+"); fcntl.flock(f,fcntl.LOCK_EX); input("held")'
```

```bash
python - <<'PY'
import fcntl, os
with open(os.environ["PROBE"], "a+") as f:
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("blocked")
    else:
        print("acquired")
PY
```

在同一测试目录再由甲机执行 `mkdir "$PROBE.dir" && ln "$PROBE" "$PROBE.link"`，乙机检查 `test -d "$PROBE.dir" && test "$PROBE" -ef "$PROBE.link"`。若目录或硬链接检查失败，先换合适的共享存储。不能保证跨机互斥时不要多机共写。

## 调度和故障

G02 主批 96 块，按题触发追加。G03 主批 320 个前缀块，每块比较两个 Worker，可能追加 192 块。每台并发最多领取 8 块。G02 每台八卡均为 4B，G03 前四卡服务 4B、后四卡服务 9B。两批不得同时占用同一张卡。优先让两批先后复用 12 组。G02 已启动时可在剩余整机上独立跑 G03。进程退出后按平台能力释放资源。初次准备记录 NODES，上限 12。中断后可用原 OUT 和不多于原计划的节点数恢复，编号仍从 0 开始。暂停时不领取新任务，全部进程退出后才能处理未验收的块。相同故障再次出现则停止重试并反馈。

节点数决定并行度。96 卡分配一小时对应 96 GPU 小时，实际用时尚未测量。按[回传说明](SYNC.md)单独记录失败与空闲在内的真实分配。脚本不直接向集群提交作业。
