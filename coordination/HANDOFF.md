# 执行端 Agent · G02 和 G03

**先查旧目录。** G02 已经在做或已经做完时，保留原提交、旧 RUN、OUT 和作业。新版本只补 G03，直接看下方单批入口。两批都没建时用联合入口。G02 子目录保持上一次交付的原件，其中“只跑 G02”限定该子目录的入口，本次联合范围按本页执行。只用本地 GPU，模型冻结。禁止改题单、跑训练或自动上传结果。

## 1　准备机手动取版本

将研究方给出的完整提交号设为 REV。使用空闲准备目录。若有未改动且未被作业占用的 main 副本，可以手动 `git pull --ff-only origin main` 后核对提交。已有训练副本不改。以下命令在新目录取得确定的版本。

```bash
set -euo pipefail
umask 077
: "${REV:?请填研究端发来的完整提交号}"
mkdir VerifierScientist-"$REV"
cd VerifierScientist-"$REV"
git init
git remote add origin https://github.com/YujunZhou/VerifierScientist.git
git fetch --depth=1 origin "$REV"
git checkout --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
```

激活已验证的 Python 3.11 推理环境。在联网准备机设置模型父目录，复用已有 Qwen3.5-4B。下列 fetch 只下载缺少的型号，已有非空目录先校验，校验失败保留现场。两种原版模型、代码和依赖放到计算端。[环境与离线导出](../docs/PREPARATION.md) · [首次多机锁检查](../docs/DISPATCH.md)

```bash
export MODELS=/private/models
python g03/dual_models.py fetch --root "$MODELS"
```

## 2　执行环境与两种入口

下面均从本次仓库根目录运行。示例路径换成真实共享绝对路径，OUT02 和 OUT03 分开，**新目录由脚本创建**。每机导出相同变量和依赖。优先 12 组整机，每组独占同型号 8 张 H200 或 H100，每个节点入口需显式继承分配的八个不同 CUDA_VISIBLE_DEVICES。不要用 torchrun 再复制入口。

```bash
umask 077
export MODELS=/private/models
export OUT02=/shared/private/vs-g02-01
export OUT03=/shared/private/vs-g03-01
export NODES=12
```

**两批都未开始。** 同环境执行一次 `bash both.sh prepare`，包含 CPU 测试、来源及权重校验。先准备 G03，再准备 G02。确认两次 PREPARED 后再占卡。若仅一批准备成功，保留它，对另一批用单批入口补齐准备。

|平台|开始计算|结束|
|---|---|---|
|已有 Slurm 多机分配|在分配内执行一次 `bash both.sh slurm`|先跑 G02 并汇总，再用同一分配跑 G03 并汇总|
|其他平台或独立节点|每台执行一次 `bash both.sh node "$GROUP_INDEX"`，节点号从 0 到 NODES 减一|每台完成本机 G02 并释放服务后自动接 G03。所有节点退出后执行一次 `bash both.sh collect`|

**已有 G02，只补 G03。** 原 G02 使用原版入口，不动正在跑的进程。确保新 G03 输出目录不存在。可以在空闲整机上直接跑，不需要旧批返回包。若已有 G03，先以原版本检查状态，跳过 prepare。

```bash
export OUT="$OUT03"
bash g03/g03.sh prepare
# 在已有 Slurm 整机分配里执行
bash g03/g03.sh slurm
```

手动节点模式将最后一行换成每台 `bash g03/g03.sh node "$GROUP_INDEX"`。全部退出后执行一次 `bash g03/g03.sh collect`。两种模式互斥。单补 G02 时同理使用 OUT02 和 g02/g02.sh。脚本只在现有分配内运行，实际申请和释放由执行端处理。

## 3　暂停、恢复与交回

- 运行时查询 `bash both.sh status`。只运行一批时用其单批 status。暂停时在对应 OUT 下创建 PAUSE。若要暂停联合执行，在两个 OUT 都创建。已领块处理完再退出。停机、恢复和补齐仅针对对应批次。
- 联合入口某步失败时保留现场。单独检查每批状态。可用独立资源继续未受影响的批次，不重复初始化、重算已完成批次或复用其输出目录。[G02 恢复](../g02/README.md) · [G03 恢复](../g03/README.md)
- 正常时无需等待人工反馈。看到 complete 或 complete_after_retry 后释放资源。分别标明 G02、G03，私下交回各自的 return.zip 和[实际分配记录](../docs/SYNC.md)。已交过的包不重复发送。计算端不需要 GitHub 写权限。
