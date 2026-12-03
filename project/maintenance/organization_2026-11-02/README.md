# 2026-11-02 项目目录归拢

## 本次变更

| 原路径（相对工作区） | 统一入口下的位置 | 操作 |
|---|---|---|
| docs/VerifierScientist/ | docs/ | 物理移动，原路径保留软链接 |
| slides/ | slides/ | 物理移动，原路径保留软链接 |
| auditharness_paper/VerifierScientist_For_TrustAgent_RL/ | paper/ | 新增入口，原仓库未移动 |
| harnessaudit_verl/ | code/ | 新增入口，原代码未移动 |
| HarnessAudit-main/ | benchmark/ | 新增入口，原基准未移动 |
| ha_runs/ | results/ | 新增入口，原结果未移动 |

三个当前slides制作/核查脚本只修改工作区根目录定位；报告正文、PPT/PDF、历史版本、图表、原始指标不修改。文档索引与制作README更新入口，新增项目README、slides索引和参考说明。

## 核查材料

- `migration_manifest.json`：迁移前文件清单与哈希、保护文件哈希、允许编辑的文件列表。
- `link_manifest.json`：所有新增软链接的相对目标。
- `before/`：修改前的文档索引和当前slides制作脚本；其他搬迁文件不复制，避免多份正文。
- `verification.json`：迁移后完整性、链接与脚本定位检查结果。
- `slides_checks.json`：从新旧入口执行现有核查脚本的命令、退出状态和核查结果记录。

## 如需撤回

先确认没有并行写入。取消旧`docs/VerifierScientist`和旧`slides`两个软链接（只移除链接本身，不碰目标文件），将`VerifierScientist/docs`和`VerifierScientist/slides`分别移回原路径；再用`before/`中的五个备份恢复本次修改的README与脚本。当前新增的索引页可以保留作为整理记录。不要盲目覆盖整理后另有编辑的文件，应先比较差异。

`paper/code/benchmark/results`只是入口链接；它们的原文件始终没有搬迁。它们可以独立移除，不能递归删除链接内的内容。`maintenance/`保留此次记录。
