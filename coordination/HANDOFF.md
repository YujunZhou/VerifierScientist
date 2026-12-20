# 给执行端的交接说明

**研究方私下通知有更新后，再手动拉取。** 计算端不轮询 GitHub。新结果只保存在执行端。双方确定传递方式前，不上传、不外发，也无需另建结果仓库或配置写入凭据。

## 第一次运行

先看 [当前状态](STATUS.md)、[版本与评分口径](../docs/HARNESS.md) 和 [历史对照](../results/README.md)，再按 [运行说明](../README.md) 操作。模型在准备机下载。任务输入单独提供。只需要读取公开仓库的权限。不要改用旧历史中的数据。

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
