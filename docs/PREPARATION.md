# 准备机操作

将模型和运行目录放在代码仓库外。模型从官方仓库下载，两份数据包随代码提供。执行机不需要访问互联网。以下示例均在代码目录运行。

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

[公开数据包](../bundles/README.md)已包含指定版本 HarnessAudit 的两域任务和沙箱运行材料。克隆仓库后保留整个 `bundles/` 目录。准备机可执行以下命令核对传输完整性。

```bash
(cd bundles && sha256sum -c SHA256SUMS)
```

**常规路径**　按[首页](../README.md)初始化。清除旧的 `SOURCES` 和 `HOLDOUT`，由程序将来源包安装在新批次中。完整双向终评使用 `SCOPE=full BUNDLED_HOLDOUT=1`。未启用终评时，程序只使用来源包。只做先导时用 `SCOPE=pilot BUNDLED_HOLDOUT=0`。

**复用同版目录**　若多个批次需共用同一只读来源目录，可选用下列命令。输出子目录必须尚不存在。只在需要覆盖默认来源路径时设置 `SOURCES`。

```bash
export INPUT_ROOT=/private/inputs
python3 scripts/unpack.py sources --from-dir "$PWD/bundles" --dest "$INPUT_ROOT"
export SOURCES="$INPUT_ROOT/sources"
```

已有同版本的独立终评原件时，可设置 `BUNDLED_HOLDOUT=0` 并指定 `HOLDOUT=/private/inputs/holdout`，其下应含 `finance/` 和 `daily_life/`。只在需要重新制作输入或核对原件时参考[分域导出](HARNESS.md)。版本不符时核对提交和文件完整性，保留所有摘要检查。
