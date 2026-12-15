# PDH-Zero · Branch19

[实验报告](research/branch19/Branch19.md) · [文献与预设](research/branch19/literature19.md) · [逐节点结果](research/branch19/branch19/histories.csv)

4096 个新节点的配对实验未达到晋级条件。继续使用 RC4.1。

1. 从 [Branch18 发布页](https://github.com/NgKiuTung/PDH-Zero/releases/tag/experiment-branch18) 下载 32 个分卷与 join18.py，在空目录运行 python join18.py 得到 PDH-Branch18-Local.zip。
2. 从 [Branch19 发布页](https://github.com/NgKiuTung/PDH-Zero/releases/tag/experiment-branch19) 下载 PDH-Branch19-Update.zip，核对 SHA-256 为 1d58d8a50c492e2590d5697fea143c301d075bcda42e1db435e04d03eb98ae2c。
3. 将两个 ZIP 解压到同一空目录，按报告复核。也可以把本分支 research/branch19/pack19.py 与两个 ZIP 放在同一个目录，运行 python pack19.py 合并为完整包。
# PDH-Zero · Branch18

本分支保存中盘供牌预测与攻防排序实验。正式出牌策略仍为 RC4.1。历史存档范围见 [ARCHIVE_SCOPE](ARCHIVE_SCOPE.md)。

- [研究报告](research/branch18/Branch18.md) 和 [文献与预设](research/branch18/literature18.md)
- [模型代码](research/branch18/model18.py) 和 [独立复核](research/branch18/natural18/effects.json)
- [完整实验包](https://github.com/NgKiuTung/PDH-Zero/releases/tag/experiment-branch18) 和 [SHA256 校验值](research/branch18/SHA256SUMS)

源码目录供浏览。复核请将 Release 中的 PDH-Branch18-Local.zip 解压到空目录，按报告执行。包含训练依赖、冻结权重、牌谱和实验输出。history-delta.zip 只作历史归档，按版本保存 Branch8 至 17 的成员清单及相对完整包不同的文件。以各版本目录下同名文件优先，其余按清单从完整包取出。可还原文件内容，重新压缩后的 ZIP 字节可能不同。旧版弃用方法仅留档，Branch18 未使用岭回归。
下载 Release 中的 PDH18.part00 至 PDH18.part31 及 join18.py 到同一个空目录，执行 python join18.py 即可合并并自动校验完整 ZIP。也可用 gh release download experiment-branch18 -R NgKiuTung/PDH-Zero 下载全部附件。

