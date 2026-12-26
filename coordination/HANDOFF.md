# G04.2 诊断交接

核对[现场状态](STATUS.md)。当前唯一派单是[只读核账和单机复现](../audit042/README.md)，一台八卡，执行一次。务必保留标准输出，结果只回匿名文字。

代码在准备机另放一份。只在没有作业使用的干净新副本更新，可以手动 `git pull --ff-only`，随后检出派单完整提交，核对 `git rev-parse HEAD`。无 Git 时按[离线导出](../docs/PREPARATION.md)保留 REVISION。不要更新运行过原批的目录。

旧 OUT 用 SOURCE_OUT 指定。禁用原批的 prepare、node、recover、collect 和任何补跑。受限文件只由原授权作业身份读取。无需上传文件或写仓库。
