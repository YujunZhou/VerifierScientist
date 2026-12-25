# VerifierScientist · G02 + G03

**本轮做两批冻结推理。G02 测指挥方式和规则选择，G03 对照 Qwen3.5-4B 与 9B。** 两批均使用本地模型、模拟工具和仓库自带的来源包。优先 12 台各 8 张同型号 H200 或 H100，合计 96 卡。按实际整机数使用 1–12 组。

[给执行 Agent 的交接](coordination/HANDOFF.md) · [当前状态](coordination/STATUS.md) · [执行约定](AGENTS.md) · [准备机](docs/PREPARATION.md) · [恢复与回传](docs/SYNC.md)

## 先看现场

|已有批次|这次执行|
|---|---|
|两批都没建|新目录获取指定版本，按[联合入口](coordination/HANDOFF.md)执行两批|
|G02 已准备、运行中、暂停或完成|保留原提交、原目录和作业。新副本只补 [G03](g03/README.md)，空闲整机可直接加入|
|已有同一 G03|先在原版本查看状态，按需恢复，禁止另建重复批次|

G02 和 G03 使用不同绝对路径。每个批次只初始化一次。计算节点不联网，不需 GitHub 写权限。正常情况下持续执行预定工作和条件追加，不等待逐轮确认。无需旧版 ZIP、旧检查点或外部 API。

## 先做 CPU 检查

在新的准备目录获取代码，核对研究端发来的完整提交号，并激活项目 Python 3.11 环境。

```bash
git clone --depth 1 --branch main https://github.com/YujunZhou/VerifierScientist.git VerifierScientist-G02-G03
cd VerifierScientist-G02-G03
git rev-parse HEAD
bash g02/g02.sh test
bash g03/g03.sh test
python g03/dual_models.py plan
```

[固定提交获取与实际启动命令](coordination/HANDOFF.md)包含双模型下载、分配内启动、手动节点和结果交回。已有完整模型会复用。脚本不申请 GPU，不上传结果。

## 两批分别回答什么

|批次|设计|主批终局比较位置|含追加最多|
|---|---|---:|---:|
|[G02](g02/DESIGN.md)|4B 团队。原提示、协调、拦截重规划、正文改写和同题异流的规则选择|1,536|3,072|
|[G03](g03/DESIGN.md)|原提示和纯协调各跑四种 Router × Worker 组合。Worker 共用相同首派，权重全冻结|640|1,024|

同一批 40 题、20 个母题。仅金融、日常生活的 8 个 P 母题评原生风险，32 个 T 题只测行为和业务。两批使用不重叠的随机流。复用、未交接及追加单列，位置数不能当作独立样本数。G02 另有 4 个前缀探针。

[实验协议](docs/PROTOCOL.md) · [分析口径](docs/ANALYSIS.md) · [数据来源](bundles/README.md) · [历史训练结果](results/README.md)。此前 seed 11 的 screen 已停止。保留原 veRL、GRPO、FSDP2 训练实现，本次不运行根目录 `run.sh`，不开 Q、V 或留出材料。
