# 准备机操作

将模型和运行目录放在代码仓库外。模型从官方仓库下载，两份数据包随代码提供。执行机不需要访问互联网。以下示例均在代码目录运行。

## 模型

主模型是 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)，原版未量化，约 9.34 GB。训练和冻结服务从同一份原版文件分别加载。每组有多个 SGLang 副本，训练参数只更新 veRL 的 Router。本轮只需主模型。完整提交号、文件名、字节数与校验值见 [版本清单](../scripts/models.lock.json)。

在获准联网的机器上执行以下命令。若已安装项目依赖，可以省略安装步骤。下载使用 [Hugging Face 的 snapshot_download](https://huggingface.co/docs/huggingface_hub/en/guides/download)，限定仓库、提交和文件名。下载期间不要设置 HF_HUB_OFFLINE=1。

```bash
umask 077
export MODEL_ROOT=/private/models
python3 -m pip install 'huggingface-hub==1.27.0'
python3 scripts/models.py plan
python3 scripts/models.py fetch --root "$MODEL_ROOT"
export MODEL="$MODEL_ROOT/Qwen3.5-4B"
```

模型下载只在准备机执行。计算端挂载完全相同的模型文件，按实际位置设置 MODEL_ROOT 和 MODEL。离线核对如下。

```bash
python3 scripts/models.py verify --root "$MODEL_ROOT"
```

校验失败先核对磁盘、文件完整性和版本。不要用其他规模、量化版、Base 版或旧适配器替代。代码仓库不提供模型文件。

## 数据包

[公开数据包](../bundles/README.md)已包含指定版本 HarnessAudit 的两域任务和沙箱运行材料。克隆仓库后保留整个 `bundles/` 目录。准备机可执行以下命令核对传输完整性。

```bash
(cd bundles && sha256sum -c SHA256SUMS)
```

`bash run.sh init` 自动将来源包安装到新批次的 `$RUN/inputs/sources`。无需手工解包或另找题单。已有同版目录时可用绝对路径 `SOURCES` 指向它。`HOLDOUT`、`ALTERNATE` 保持未设置，`BUNDLED_HOLDOUT=0`。不要将旧配置直接带入本批。
