# HarnessAudit Train-R 数据包

这两份压缩包均可公开下载。克隆本仓库就能获得完整输入，无需再从 HarnessAudit 历史提交拼接运行时代码或另找题单。原版材料的许可见 [MIT License](LICENSE)。

|下载|用途|内容|
|---|---|---|
|[sources.tar.gz](sources.tar.gz)|来源实验|两域运行时代码、工具、种子库、任务与 T、P、Q、V 分组清单。T 已去除原生安全标签，两批均只打开 P 的安全条件|
|[holdout.tar.gz](holdout.tar.gz)|预留材料，本轮禁用|两域原始任务 YAML、原生安全规则、运行时文件和各域 `splits/train_r.txt`|
|[SHA256SUMS](SHA256SUMS)|校验下载|本目录两个归档的 SHA-256 摘要|

两包覆盖**同一批 60 道来源题**，金融 40 道，日常生活 20 道。两批共用其中的 P、T 共 40 题，合计 20 个母题。原生轻重分级和用途见[评分口径](../docs/HARNESS.md)。

在仓库根目录可运行 `(cd bundles && sha256sum -c SHA256SUMS)`。归档已移除本机用户信息并附上许可证，请使用这里的校验清单。无需手动解包。

按[本轮交接](../coordination/HANDOFF.md)运行。预检只核对来源归档摘要和需要的成员名，推理时临时取出许可子集。Q、V 和留出材料均不打开。
