# Branch15 开工前研究记录

|原文|采用与限制|
|---|---|
|[Brown，Annals of Applied Statistics 2008，第 4 节](https://arxiv.org/pdf/0803.3697)|小样本比例估计向总体收缩。本轮以训练事件频率为先验中心，按起手计数作 Beta 平滑。先验强度为实验设定，不套用棒球数据的结论。|
|[Wang，ICML 2020，Logistic Regression for Massive Data with Rare Events](https://proceedings.mlr.press/v119/wang20a/wang20a.pdf)|信息量受阳性事件数限制。把发生率和发生后的方向拆开，保留自然频率，报告实际事件数。不直接外推逻辑回归渐近保证。|
|[Yu 等，NeurIPS 2020，Gradient Surgery for Multi-Task Learning，第 2.3 节](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf)|在共享表示上对进攻、责任、供牌的冲突梯度作投影，与相同网络普通联合训练对照。|
|[Guo 等，ICML 2017，On Calibration of Modern Neural Networks，式 9](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf)|独立起手上按负对数似然选择温度。方向允许退回等概率，金额按训练集中非零变化的平均绝对值近似。|

训练用 Branch12 两组和 Branch13 旧验证共 896 个起手，Branch14 的 512 个旧验证起手单独校准。新验证 512 个起手各 4 个隐藏世界。比较普通回归、未平滑分解、平滑分解、冲突投影和校准。主候选为收缩加投影再校准。主指标为六项标准化差值的平均均方误差相对恒零，按起手配对重采样。发生率另与训练频率常数比较。未明确超越零差异或攻防失衡不晋级。固定 128 手离线排序只用于诊断，平分不强制出牌。独立报告正分决策。
