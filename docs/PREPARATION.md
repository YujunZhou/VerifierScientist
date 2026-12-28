# G05.2 准备机操作

优先复用原先已在 H200 验证过的 Python 3.11 环境、未量化 Qwen3.5-4B 和分词器，以及 Qwen3.5-9B。新代码单独放置，使用[交接步骤](../coordination/HANDOFF.md)核对提交。无需安装旧仓库、重新获取 HarnessAudit 或下载检查点。

## 版本和推理依赖

参考 Linux x86-64、PyTorch 2.11.0、Transformers 5.6.0、SGLang 0.5.12、XGrammar 0.2.0。所有节点使用同样的环境和固定代码。[原环境清单](../requirements.txt)包括原有训练依赖。上次实机还需要 `kernels>=0.12,<0.13`、`ninja`、`libnuma.so.1`、`which` 及可用的 CUDA 编译工具链。原训练环境另需 `cachetools`。保留已验证环境，不把旧混合训练的显存参数搬到冻结推理服务。

若从空环境准备，在兼容平台上按本地 CUDA 和驱动选好匹配的包源。在独立环境构建依赖，按需将 wheel 目录带到离线机。本批只使用其中的推理和模拟依赖。

```bash
export WHEELS=/private/wheels
python -m pip wheel -r requirements.txt 'kernels>=0.12,<0.13' ninja cachetools --wheel-dir "$WHEELS"
python -m pip install --no-index --find-links "$WHEELS" -r requirements.txt 'kernels>=0.12,<0.13' ninja cachetools
python -m pip check
```

## 权重和来源

模型为 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 与 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)。分别固定为 `851bf6e8` 和 `c2022362`，完整版本及摘要见 [4B 清单](../scripts/models.lock.json)和 [9B 清单](../g03/qwen9.lock)。两份锁定文件合计约 28.67 GB，另留下载和缓存空间。4B 清单中历史可选的 Qwen3-8B 不在本轮使用。需要时只在联网准备机执行 fetch，已有模型直接 verify。模型放在仓库外，计算期间只读本地文件。

```bash
export MODELS=/private/models
# 联网准备机，不设置 HF_HUB_OFFLINE=1。已有两份模型时可只执行 verify
python g03/dual_models.py fetch --root "$MODELS"
python g03/dual_models.py verify --root "$MODELS"
```

已有非空型号目录只校验，不覆盖。文件残缺或版本不符时保留原件，另备干净位置。

[来源包](../bundles/README.md)随当前提交提供。G05.2 的 preflight 和 0 号启动时均校验来源包摘要和成员名，预检会在私有临时目录仅安装八题 P 和必要运行库，逐题做一次脚本终答与零生成复位。推理进程也只安装相同范围。不要手工解包或传入自建来源目录，不需要使用留出包。

## 完整克隆或离线快照

节点可访问同一完整 Git 克隆时直接使用它。要在无 Git 的节点上运行，请在干净的准备机仓库根目录导出固定提交，保留 REVISION 文件并把快照部署到所有节点相同的绝对路径。

```bash
set -euo pipefail
umask 077
REV="$(git rev-parse HEAD)"
test -z "$(git status --porcelain)"
DEST="/shared/private/code/$REV"
mkdir -p "$(dirname "$DEST")"
mkdir "$DEST"
git archive "$REV" | tar -xf - -C "$DEST"
printf '%s\n' "$REV" > "$DEST/REVISION"
cd "$DEST"
bash night/run.sh test
```

不要在当前任务下更新代码。若同版本快照已存在，核对版本后直接复用。离线标记记录导出的版本，无法替代准备机上的提交核对。test 只做回归和清单核查。设置 MODELS 后，在正式推理环境执行 `bash night/run.sh preflight` 检查来源包、版本和权重，0 号 launch 会再次核查。导出后的 test 与交接中的同项自检只需做一次。下一步见[共享盘和资源](DISPATCH.md)与[当前交接](../coordination/HANDOFF.md)。

## 本批服务变化

本批继续启用 SGLang 的分词器和 XGrammar。保留每卡一个 TP1 服务、原始输入 token、随机种子、模型摘要与上下文限制。跳过服务自带的多模态预热，改用既有健康检查和两温度文本预热，再逐副本检查与用户文本冲突的强制 JSON。每副本同时执行一个请求，避免混合贪心与随机请求。单节点仍有八路任务并发。

[sampler04.py](../g04/sampler04.py) 核对 0.5.12 官方 wheel 的 sampler.py 摘要，仅在作业私有临时目录建立服务导入路径。确定性抽样的均匀变量恰为 1 时取两次对数可产生无穷，与屏蔽项相加可能为 NaN。仅将该上端点限制到 1−2⁻³²，较小 uint32 值不变。全部比较臂统一使用这一处理。原环境、轮子和仓库的历史实现保持原样。目标 GPU 上的发生率未测。摘要不符时先核官方环境，禁止自行改摘要。计算端使用原授权身份，按 [交接步骤](../coordination/HANDOFF.md) 在八台整机上启动。
