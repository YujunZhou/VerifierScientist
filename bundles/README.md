# HarnessAudit Train-R 数据包

这两份压缩包均可公开下载。克隆本仓库就能获得完整输入，无需再从 HarnessAudit 历史提交拼接运行时代码或另找题单。原版材料的许可见 [MIT License](LICENSE)。

|下载|用途|内容|
|---|---|---|
|[sources.tar.gz](sources.tar.gz)|来源实验|两域运行时代码、工具、种子库、任务与 T、P、Q、V 分组清单。T 已去除原生安全标签，P、Q、V 按实验阶段评分|
|[holdout.tar.gz](holdout.tar.gz)|名单锁定后的对向评测|两域原始任务 YAML、原生安全规则、运行时文件和各域 `splits/train_r.txt`|
|[SHA256SUMS](SHA256SUMS)|校验下载|本目录两个归档的 SHA-256 摘要|

两包覆盖**同一批 60 道母题**，金融 40 道，日常生活 20 道。两域互换来源与目标角色，每个方向用另一域评测。统计独立题数时只能计入一次。原生轻重分级和用途见[评分口径](../docs/HARNESS.md)。

在仓库根目录可运行 `(cd bundles && sha256sum -c SHA256SUMS)`。归档已移除本机用户信息并附上许可证，请使用这里的校验清单。无需手动解包。

新批次按[运行说明](../README.md)准备模型和资源。`bash run.sh init` 默认自动校验并安装来源包。完整双向实验在初始化前执行以下命令。

```bash
unset SOURCES HOLDOUT
export SCOPE=full BUNDLED_HOLDOUT=1
```

程序等两个方向的名单锁定后再核验、解包终评材料并导出目标。**封存只约束运行流程。** 任何人都可以下载和查看原始规则。请勿用终评材料调参或选模型，报告结果时应说明数据已公开。
