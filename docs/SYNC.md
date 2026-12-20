# 可选的私有结果回传

[两端文档更新与反馈模板](../coordination/HANDOFF.md)

默认仅在批次目录下生成 `outbox`。训练、评测和本地调度不调用同步器。它由获准的汇总端单独启动，退出、断网或重试都不会阻塞下一次训练。计算节点无需远端写权限。

## 先在本机验收

要求 Linux、Git 2.28 或更高版本、与队列一致的代码和跨进程文件锁。用合成报告和临时本地裸仓库运行传输测试，全程无需网络。

```bash
python -m unittest -v tests.test_publish tests.test_report
```

要保留离线快照，先用 `export WORK="$RUN"` 指向已有批次的绝对目录，`PRIVATE` 为代码树和批次目录以外的私有目录。目录所在磁盘应有足够空间。一个批次指定一个汇总进程、一个全新的缓存目录和一个独立结果仓库。以下命令只创建本地仓库并同步一次。

```bash
umask 077
git init --bare --template= "$PRIVATE/results.git"
python -m vs.publish --root "$WORK" --remote "$PRIVATE/results.git" \
  --checkout "$PRIVATE/relay" --once
git --git-dir="$PRIVATE/results.git" show results:results/INDEX.md
```

需要持续记录时去掉 `--once`，默认每 60 秒扫描一次，`--interval` 指定正整数秒。检查点之间的临时状态可能合并，已完成的独立报告会保留。完全离线时可由授权方使用 `git --git-dir="$PRIVATE/results.git" bundle create "$PRIVATE/results.bundle" refs/heads/results` 生成结果历史包。交付前复核可见内容和接收权限。不要传送整个缓存、批次目录或裸仓库。

## 获准联网之后

只有授权方确认脱敏范围、仓库归属和可见性后才能启用。选择独立的私有结果仓库，首次同步前确保没有 `results` 分支，禁止他人修改该分支。公开代码仓库的 results 目录仅收录人工复核过的历史参考。自动回传不向该仓库写入新批次结果。汇总端须预先配置可信 SSH 主机密钥和单独的最小权限身份。程序不会查询托管平台 API 或验证仓库是否私有，`--confirm-private` 表示操作者已经核实。不要在命令行中加入令牌。

把 `PRIVATE_SSH` 设为获准的 `git@github.com:OWNER/PRIVATE_REPOSITORY.git`。以下命令和离线方式分开使用。

```bash
umask 077
python -m vs.publish --root "$WORK" --remote "$PRIVATE_SSH" \
  --checkout "$PRIVATE/network-relay" --confirm-private --interval 60
```

- 每次记录前在 `.outbox.lock` 下读取一致快照。只收取 `summary.json`、`INDEX.md`、`DECISIONS.md` 和 `reports/<任务代号>.md`。拒绝符号链接、硬链接、额外文件、未知字段、非有限数和越过封存标记的指标。按同一模板从校验后的汇总重新生成 Markdown，逐字核对后才写入隔离的临时树。
- 固定提交身份，仅推送 `results` 分支中的 `results/` 目录。任务代号必须由批准的计划生成，禁止夹带私人标识。汇总端、队列写入者、本地裸仓库和 SSH 配置须可信。结构检查无法识别故意编码在任务名或数值中的秘密，也无法代替来源封存检查。
- `--once` 成功退出码为 0，失败为 1。持续运行时先在缓存保留每次通过验证的变更，传输失败后依次等 5、15、60 分钟，再每小时重试，实际时间对齐下一次轮询。单条 Git 命令超时 90 秒。网络中断期间不保证实时可见或实时控制。
- 保留原缓存并用相同参数重启。缓存绑定批次路径和目标。身份不符、历史分叉、已确认的远端分支消失、终态报告被改写或旧决策缺失都会阻止覆盖。遇到冲突，先比对两侧历史并恢复原缓存，不能强推。若换批次应另选目标和缓存。

## 明确选择后才能接收控制

默认只发布。只有单独的 `control` 分支已受保护、仅授权操作者能写入且汇总账号不能代写时，才允许追加 `--control-batch "$BATCH"`。批次标识取自本机已核实的 12 位十六进制批次号。验证依赖 SSH 和仓库分支权限，程序不验证个人提交签名。无法确认权限时只用 [本地控制](DISPATCH.md)。

控制分支根目录仅允许一个普通文件 `control.json`，最大 4096 字节。示例中的过期时间为占位值，发送时换成未来的 UTC Unix 整数秒。

```json
{"version":1,"batch":"a0123456789b","seq":1,"expires":0,"action":"pause"}
```

`pause` 和 `resume` 不增加字段。`cancel` 需要 `name`，`reorder` 需要 `name` 和整数 `priority`，绝对值至多一百万。调序和取消只影响等待项。暂停阻止新领取，运行中任务到达下一检查点后让出执行权，恢复时从已验收的父状态重放未提交段。进程若已退出，恢复后仍需按运行手册重启。预算和紧急停机由本地管理。

同步器只读最新分支顶端，不检出远端文件，不执行远端脚本。每次只发布一条指令，待本地控制记录确认后再发下一条。递增序号保存在队列的 `.dispatch/control-<批次>`，执行前先持久化序号以防重复。崩溃、过期或任务状态变化都可能使该序号被消耗，核实后用更高序号重发。无效或重复指令记录到汇总端标准错误流，不上传本地审计记录。
