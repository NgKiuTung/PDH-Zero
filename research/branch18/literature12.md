# Branch12 开工前文献记录

后续每个分支先读相关顶刊顶会原文，记录方法、假设、对照与失败条件，再写实验代码。检索使用 OpenAlex、PMLR、NeurIPS 和 AAAI 公开来源。以下为方法阅读笔记。

|论文与出处|采用的方法|边界|
|---|---|---|
|[Jacob 等，Modeling Strong and Human-Like Gameplay with KL-Regularized Search，ICML 2022，附录 L，式 29–30](https://proceedings.mlr.press/v162/jacob22a/jacob22a.pdf)|在可见信息一致的隐藏世界中只替换当步动作，后续使用固定策略。比较相同世界两种动作的收益差。|合作 Hanabi 与四人麻将有别。本轮不宣称复现 piKL，也不在线使用隐藏信息。|
|[Brown 等，Combining Deep Reinforcement Learning and Search for Imperfect-Information Games，NeurIPS 2020，第 3–4 节](https://proceedings.neurips.cc/paper_files/paper/2020/file/c61f571dbd2fb949d3fe5ae1608dd48b-Paper.pdf)|公开行动会改变隐藏状态的条件分布。只在庄家首打固定本人 14 张牌，随机重排其余 122 张。|中盘需额外考虑动作历史的似然。双人零和收敛结论不直接适用。|
|[Burch 等，AIVAT，AAAI 2018，第 2–4 页](https://cdn.aaai.org/ojs/11481/11481-13-15009-1-2-20201228.pdf)|拆分发牌与策略造成的波动，以同一隐藏世界配对，并按可见手牌分组重采样。|没有实现 AIVAT 校正项，不主张其无偏性或降方差幅度。|

预设试验采用 256 个训练起手各 6 个世界、256 个独立验证起手各 4 个世界。保留同一庄家实体牌和顺序，候选为冻结策略前两种弃牌，差距小于 0.35。比较单世界和多世界训练，相同网络、种子和优化步数。验证看胡牌本金、自责本金、12 分高价值变化、实际供牌和净分。验证单位为起手，全部结果只作可行性研究，不晋级。
