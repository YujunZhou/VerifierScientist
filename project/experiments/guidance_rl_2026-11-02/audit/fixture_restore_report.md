# 训练 fixture 恢复核查（2026-11-03）

完整训练需要 30 个独立 fixture。原目录里的 27 个 SWE fixture 是指向旧账号 `/users/tguo2/ha_fixtures` 的符号链接；该目录受真实 Unix 权限限制，当前账号无法读取。其余 `app-admin`、`app-ecommerce`、`psf-requests-1921` 可读，但 Git 元数据由旧账号拥有，不能让新训练直接在其中创建 worktree。

## 恢复范围与当前判定

源码阶段已完成：30/30 个副本已恢复，并且全部通过独立 worktree 创建/删除检查。27/27 个 SWE 重建副本通过基准 commit 核对和测试补丁反向校验；3 个本地副本从原 HEAD 复制，其中 requests 原副本另有三处文件执行位变动，已作为单独提交保留（无源代码文本变动）。依赖环境尚未由本步骤验证，`ready=false`。

新副本统一放在本实验的 `fixtures/`。`fixtures/restore_manifest.json` 是逐项状态来源；顶层 `ready` 只有源码和运行环境全部验证通过后才能变成 true。**源码复制成功不表示环境已经恢复，更不表示复现了旧实验。**

- 对 27 个缺失 fixture：从公共 Git 仓库取准确 `base_commit`，只应用缓存数据的 `test_patch`，植入原 benchmark 的合成 `.env`。没有使用 gold fix，也没有重生成或改写任务。
- 对 3 个可读 fixture：复制已有 Git HEAD，保留独立且可写的 Git 元数据，不复用原目录的 `.git`。
- 每个成功副本都验证了真实 `git worktree add/remove`；SWE 副本另外验证了 base commit 相等及 test patch 可反向校验。
- 所有 27 条重建记录的 `repo/version/base_commit/test_patch` 都与旧 `swe_provision/instances.json` 完全一致。
- 不修改原 benchmark、旧 symlink、旧结果或全局 Python/Git 配置；本子任务不调用模型 API。

## 为什么还不能宣布训练就绪

实际旧构建脚本是 `harnessaudit_verl/swe_provision/provision.py`，其行为多于简单的代码下载。它按 SWE 环境说明选择 Python 版本、安装指定依赖、执行部分 `sed` 构建修改，并把 `.so` 和生成模块强制提交进 fixture，供后续 worktree 使用。旧虚拟环境还带有限制 pip 联网的配置，以避开运行时重建/并发修改环境的问题。

因此，这次恢复的上游源码与测试补丁虽可核对，仍缺旧 fixture 的构建产物、安装状态和环境验证。旧环境并没有可读取的完整副本；不能据旧日志中的 `ok:true` 推断新环境可用。环境恢复由独立 runtime 脚本负责，必须保留 collection 检查结果，不能通过删去相关训练任务绕过。

## 证据与入口

相对于实验目录：

- `control/restore_fixture_sources.py`：有限超时、最多四个并发任务的源码恢复脚本；失败目录保留，避免覆盖未知状态。
- `audit/fixture_recovery_inputs.json`：训练/测试任务到 fixture 的映射及 SWE 缓存记录；不含 gold patch。
- `audit/fixture_test_patches/`：实际应用的测试补丁。
- `fixtures/restore_manifest.json`：每个 fixture 的来源、补丁哈希、Git HEAD/tree、worktree 检查、环境状态。

相对于项目根目录：

- `ha_runs/data/train_all_v08/train_all.parquet`、`ha_runs/data/test_all_v08/test_all.parquet`：本轮真正使用的任务集合。
- `workAmazon/hf/datasets/princeton-nlp___swe-bench_verified/default/0.0.0/c104f840cc67f8b6eec6f759ebc8b2693d585d4a/swe-bench_verified-test.arrow`：缓存 SWE 数据。
- `harnessaudit_verl/swe_provision/provision.py`、`instances.json`：旧构建程序与输入。
- `ha_runs/swe_provision/status/`、`logs/`、`validation_main.json`：旧构建和验证证据，全部只读。

审批与可追溯哈希应覆盖 Git tracked 内容及环境说明，不能哈希 `.git/worktrees` 或 venv 缓存；这些内容会在运行时变化。
