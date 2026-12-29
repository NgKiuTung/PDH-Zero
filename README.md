# PDH-Zero · Branch21

[实验报告](research/branch21/Branch21.md) · [文献与预设](research/branch21/literature21.md) · [独立复核](research/branch21/confirm21/effects.json)

两批共 4096 个中盘历史，采用同墙反事实续局与分时段责任预测。未证实后续本金稳定下降，保留 RC4.1。

依次解压 Branch18 完整包、Branch19 和 Branch20 增量包，再将 [Branch21 增量包](https://github.com/NgKiuTung/PDH-Zero/releases/tag/experiment-branch21) 解压至同一目录，运行 python -B verify21.py。增量包 SHA-256 为 128796460234e71ec1adb96059a15c15f271fc676f6ab4dd5f0ad363bf484d1c。请保留原始换行。
# PDH-Zero · Branch20

[实验报告](research/branch20/Branch20.md) · [文献](research/branch20/literature20.md) · [独立复核](research/branch20/confirm20/effects.json)

两批共 8192 个中盘节点。联合保护减少了当手点炮本金，但后续责任上升。保留 RC4.1。

按下方步骤解压 Branch18 和 Branch19，再将 [Branch20 增量包](https://github.com/NgKiuTung/PDH-Zero/releases/tag/experiment-branch20) 解压到同一目录，执行 python -B validate20.py。增量包 SHA-256 为 73bb26d1c68310bfc07d99826e7a0e5e4f93f039e1d324bac471194e39619d71。请使用发布附件内的源码复核，Git 工作区的自动换行转换会改变源码哈希。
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



