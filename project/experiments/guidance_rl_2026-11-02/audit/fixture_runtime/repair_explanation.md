# 本轮环境阻塞修复说明

本轮仅修改新建fixture副本、其专用虚拟环境和恢复控制脚本；原benchmark任务和旧结果均未改动，未调用模型API，未操作GPU作业。

原清单30项中25项通过。剩余问题如下：

| fixture | 根因 | 修复与验收 |
|---|---|---|
| pytest 7432 / 7521 / 7982 | 浅克隆没有版本标签，setuptools-scm生成0.1，触发pytest自身minversion检查；原构建的临时隔离环境也未保留SCM包 | 从旧日志恢复精确生成版本，并把原pyproject已声明的SCM构建依赖安装到专用venv；没有修改测试逻辑。随后base必须真实测试失败、gold两个并发worktree均成功 |
| matplotlib 23476 | 浅克隆的版本推断经过不兼容SCM入口，构建失败 | 使用旧日志的精确SCM版本元数据，沿用原spec与已装依赖完成编译；生成的.so等产物被Git记录，随后严格base/gold验证 |
| pylint 4604 | cached test_patch导入IS_PYPY，该符号由gold修复新增；旧validation记录base退出码4，gold两次通过 | 不把gold代码写入训练fixture。仅为这个fixture且精确匹配缺IS_PYPY时，允许base收集失败；必须额外在临时gold worktree中收集成功，并通过两个并发gold执行 |

SCM版本分别为：pytest 5.4.1.dev593+ge6e300e72.d20261008、6.0.0rc2.dev51+g41d211c24.d20261008、6.2.0.dev154+ga7e38c5c6.d20261008；matplotlib 3.6.0.dev2718+g33a0599711.d20261008。它们直接来自旧构建日志，不是猜测的发行标签。

控制代码：control/fixture_runtime_repair.py、control/fixture_runtime_recover.py。证据在audit/fixture_runtime/repairs/*，每次尝试保留重建日志、原status、Git变更diff和result；失败不会发布ready。CPU1673094负责首轮重建和验收，CPU1673098在其后补全三个pytest的构建依赖并重验。环境ready以最新restore_manifest和runtime_result为准，提交CPU作业不代表完成验收。

## 最终验证

30/30 fixture清单已ready，主CLI的fixture_problems逐项检查返回空列表（HEAD/tree、提交的marker、可执行launcher、环境证据路径与干净工作区全部通过）。结果见repair_final_preflight.json。此次五个修复fixture的gold patch均仍可应用于已发布seed，确认没有把答案补丁预先写入训练fixture，见repair_gold_not_applied.json。

Matplotlib额外移除了与固定setuptools-scm 7.1入口冲突、且原spec不要求的vcs-versioning残留包；没有屏蔽warning或放宽其测试。pylint的collection_passed基于临时gold工作树的实际收集，base的已知缺符号事实保留在expected_base_source_import_failure中。
