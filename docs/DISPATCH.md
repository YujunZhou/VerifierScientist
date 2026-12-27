# G04.4 资源分配与共享目录

在[固定版本](PREPARATION.md)上执行[启动步骤](../coordination/HANDOFF.md)。首台用一台 8×H200，收到 WAVE_READY screen 后按其总台数和现场资源增加整机。计算端使用显式的 CUDA_VISIBLE_DEVICES，一台机器一个入口进程，每个入口管理 8 个 SGLang TP1 副本。节点之间仅通过共享目录领取任务和汇总。

## 共享盘自检

所有节点使用同一受控账户，保持时钟一致，设置 `umask 077`。WAVE_OUT 的父目录应支持全局 flock、原子 mkdir、同目录硬链接、文件 fsync 和跨机可见性。检查本地临时盘、共享存储容量、内存、CPU、端口和 inode。测试时另选空目录，不使用正式 OUT。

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

每节点 6 个 4B、2 个 9B 副本，最多并发处理 8 个领取单元。首台兼任 0 号，不等 first 退出。共用 WAVE_OUT、WAVE_ID、NODES 和型号目录。同一批最多 10 台含首台。同台多个容器也只能启动一个入口。按[交接步骤](../coordination/HANDOFF.md)管理尾部释放。程序不直接向调度器申请资源。

第一轮共 384 个含复用终局位置。仅按上次试跑 74–90 个位置用 12.88 进程 GPU 小时折算，约 55–67 进程 GPU 小时。正常路径的总位置数是第一轮的 2–8 倍。这个折算没有校正候选复用、服务初始化、评委调用和节点尾部空闲，不作为报价、时间上限或调度量。调度账与进程账分开，留存每个阶段的实测用量。
