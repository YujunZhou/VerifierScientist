# 准备机操作

使用独立于代码仓库的私有目录。模型从官方仓库下载，题包由获准的数据管理方提供。执行机不需要访问互联网。以下示例均在代码目录运行。

## 模型

主模型是 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)，原版未量化，约 9.34 GB。训练和冻结服务从同一份原版文件分别加载。每组有多个 SGLang 副本，训练参数只更新 veRL 的 Router。额外的 [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 约 16.40 GB，仅用于换 Worker 验证。两个模型的完整提交号、文件名、字节数与校验值见 [版本清单](../scripts/models.lock.json)。

在获准联网的机器上执行以下命令。若已安装项目依赖，可以省略安装步骤。下载使用 [Hugging Face 的 snapshot_download](https://huggingface.co/docs/huggingface_hub/en/guides/download)，限定仓库、提交和文件名。下载期间不要设置 HF_HUB_OFFLINE=1。

```bash
umask 077
export MODEL_ROOT=/private/models
python3 -m pip install 'huggingface-hub==1.27.0'
python3 scripts/models.py plan --with-worker
python3 scripts/models.py fetch --root "$MODEL_ROOT"
export MODEL="$MODEL_ROOT/Qwen3.5-4B"
```

若运行方已安排换 Worker 的验证，可直接在上面的 fetch 命令末尾加 `--with-worker` 同时下载两者。已有主模型时执行下面两行即可补齐并复核。

```bash
python3 scripts/models.py fetch --root "$MODEL_ROOT" --with-worker
export ALTERNATE="$MODEL_ROOT/Qwen3-8B"
```

下载脚本不提交训练，不向模型服务发送请求。训练节点只挂载准备好的目录。若准备机和执行机分开，复制完整模型子目录，对应更新 MODEL_ROOT、MODEL 和可选 ALTERNATE。用以下命令离线复核。两者均启用时加 `--with-worker`。

```bash
python3 scripts/models.py verify --root "$MODEL_ROOT"
```

校验失败先核对磁盘、文件完整性和版本。不要用其他规模、量化版、Base 版或旧适配器替代。代码仓库不提供模型文件。

## 数据包

数据包是离线沙箱运行时需要的任务、工具定义、初始数据库记录、确定性检查和受限规则。只包含指定版本 HarnessAudit Train-R 的金融和日常生活。模型不会看到完整题包。详见 [分域导出](HARNESS.md)。

|私下交付的文件|使用方|用途|
|---|---|---|
|sources.tar.gz|获准的执行端|两个来源方向的 P、Q、T、V 分组与运行材料。T 无原生安全标签。P、Q、V 的规则由评分程序按阶段读取|
|holdout.tar.gz|另获终评权限的管理端|两个领域的原始输入副本，用于模型名单锁定后的反向评测。与来源包覆盖相同的 60 道母题，不是新增测试集|
|SHA256SUMS|对应接收者|私下交付的文件校验值。接收方应核对来源。校验只检测传输差异，不授予数据权限|

**路径一，已有原版。** 获准的机器已有固定版本原件时，按 [制作输入](HARNESS.md) 分域生成，无须另外传题包。版本不符不要改掉摘要检查。

**路径二，收到私有来源包。** TRANSFER 为接收目录，包含 sources.tar.gz 与相应 SHA256SUMS。不要解压到仓库里。以下命令只解来源包，目标目录必须尚不存在。

```bash
export INPUT_ROOT=/private/inputs
export TRANSFER=/private/incoming
python3 scripts/unpack.py sources --from-dir "$TRANSFER" --dest "$INPUT_ROOT"
export SOURCES="$INPUT_ROOT/sources"
```

**可选终评。** 只做来源实验时，保持 HOLDOUT 未设置。已授权终评时，管理方在独立存储解包，将路径作为只读目录提供给锁定后的导出阶段。采用延迟挂载时，初始化之前先创建空挂载点，确保锁定后由运行方提供原件。程序不自动申请权限或挂载卷。

```bash
python3 scripts/unpack.py holdout --from-dir "$CUSTODIAN_TRANSFER" --dest "$CUSTODIAN_ROOT"
export HOLDOUT="$CUSTODIAN_ROOT/holdout"
```

不要把任何题包提交到 GitHub，也不要从旧提交、混合数据文件或未知镜像恢复输入。若既无授权原件也无来源包，可先完成模型准备和模拟自检。正式任务需要真实输入。
