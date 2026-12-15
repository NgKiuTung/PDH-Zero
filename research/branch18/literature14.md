# Branch14 开工前文献笔记与比较设计

|原文|采用的思路和边界|
|---|---|
|[Cohen 等，PVLDB，Coordinated Weighted Sampling，第 5 页](https://www.vldb.org/pvldb/vol2/vldb09-93.pdf)|多组权重的样本可能重合。三个目标分别排序，按轮次去重补足固定名额。此处不套用论文的抽样概率估计量。|
|[Lu 等，ICML 2021，Variance Reduced Training with Stratified Sampling for Forecasting Models，式 7、引理 1](https://proceedings.mlr.press/v139/lu21d/lu21d.pdf)|分层后需保持目标分布权重。本轮先在每手内平均，再对起手等权。该设计不保证神经网络误差下降。|
|[Scalable End-to-End Autonomous Vehicle Testing via Rare-event Simulation，NeurIPS 2018，第 2 节](https://proceedings.neurips.cc/paper_files/paper/2018/file/653c579e3f9ba5c03f2f2f8cf4512b39-Paper.pdf)|定向改变事件分布需要相应的似然校正。本轮保持隐藏牌条件分布不变，只改变独立续局数。试采与标签分开，不声称实现重要性采样。|

## 锁定方案

复用 Branch12 的 256 个训练起手、256 个旧验证起手。固定每臂 1536 个配对世界。深采 256×6，广采 512×3。分层和随机对照均为 512 手先试采 1 次，再独立采 1 次，半数追加 2 次。追加名额按高价值及胡牌本金、直接自责本金、实际供给赢家及供牌轮流分配，并列随机。试采全零时随机补足。每手等权。相同网络三个种子。主比较分层与随机，次比较广采与深采。新验证 512 个互异起手各 4 个世界，按评分最高的 128 个起手等量比较，另报正分和零差异预测。以起手为单位配对重采样。要求兼顾高价值净增、胡牌本金、自责本金和相对零差异的预测误差。仅限庄家首打，未达标不晋级。
