# PDH-Zero · Branch18

本分支保存中盘供牌预测与攻防排序实验。正式出牌策略仍为 RC4.1。历史存档范围见 [ARCHIVE_SCOPE](ARCHIVE_SCOPE.md)。

- [研究报告](research/branch18/Branch18.md) 和 [文献与预设](research/branch18/literature18.md)
- [模型代码](research/branch18/model18.py) 和 [独立复核](research/branch18/natural18/effects.json)
- [完整实验包](https://github.com/NgKiuTung/PDH-Zero/releases/tag/experiment-branch18) 和 [SHA256 校验值](research/branch18/SHA256SUMS)

源码目录供浏览。复核请将 Release 中的 PDH-Branch18-Local.zip 解压到空目录，按报告执行。包含训练依赖、冻结权重、牌谱和实验输出。history-delta.zip 只作历史归档，按版本保存 Branch8 至 17 的成员清单及相对完整包不同的文件。以各版本目录下同名文件优先，其余按清单从完整包取出。可还原文件内容，重新压缩后的 ZIP 字节可能不同。旧版弃用方法仅留档，Branch18 未使用岭回归。
下载 Release 中的 PDH18.part00 至 PDH18.part31 及 join18.py 到同一个空目录，执行 python join18.py 即可合并并自动校验完整 ZIP。也可用 gh release download experiment-branch18 -R NgKiuTung/PDH-Zero 下载全部附件。
