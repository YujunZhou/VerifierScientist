# G05.1 资源分配与共享目录

在[固定版本](PREPARATION.md)上执行[启动步骤](../coordination/HANDOFF.md)。首台用一台 8×H200，收到 WAVE_READY screen 后按其总台数和现场资源增加整机。计算端使用显式的 CUDA_VISIBLE_DEVICES，一台机器一个入口进程，每个入口管理 8 个 SGLang TP1 副本。节点之间仅通过共享目录领取任务和汇总。

## 共享盘自检

所有节点使用同一受控账户，保持时钟一致，设置 `umask 077`。G05_OUT 的父目录应支持全局 flock、原子 mkdir、同目录硬链接、文件 fsync 和跨机可见性。检查本地临时盘、共享存储容量、内存、CPU、端口和 inode。测试时另选空目录，不使用正式 OUT。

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

每节点启动 6 个 4B 和 2 个 9B TP1 服务，同时领取最多 8 个根。每阶段只有 8 个根。默认一台 8×H200，最多两台。跨机测试未通过就只用一台。每阶段每节点只有一个入口。第二台用 1 号，首台兼任 0 号。已有执行中的编号不重启。程序不直接调用集群调度器。

历史 G04.4 为 124.68 进程 GPU 小时 / 1,152 个终局位。按此量级粗比，A 的 48 个终局位约 5.2 进程 GPU 小时。另有 8 个锚点、2 次同种子后端复采和最多 12 次单动作备选生成。备选到指定动作立即停止，不额外跑完整余程。将锚点与重复也当作完整终局粗比约 6.3 进程 GPU 小时，另计单动作生成。回放、模型加载、引擎预热、可复用前缀、尾部等待和计量差异会改变实耗。是否放行只看[当前状态](../coordination/STATUS.md)和程序决定。以上均非硬上限。

每台机器的调度占用卡时单独记录，进程日志与调度消耗不相加。预热和业务请求分列。故障保留现场，禁止自动重提。
