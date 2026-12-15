# Branch13 研究设计与原文笔记

|出处|原文方法及本轮取舍|
|---|---|
|[Karnin、Koren、Somekh，ICML 2013，Almost Optimal Exploration in Multi-Armed Bandits，第 4 节](https://proceedings.mlr.press/v28/karnin13.pdf)|固定预算分阶段缩小候选集。本轮保留每手两种动作，按优先级选一半起手补采，未将不同起手视为同一动作集合。|
|[Garivier、Kaufmann，COLT 2016，Optimal Best Arm Identification with Fixed Confidence，第 3 节](https://proceedings.mlr.press/v49/garivier16a.pdf)|区分采样与停止，保留探索下限。两弃牌共享世界且目标含多种指标，不引用独立臂的最优性保证。|
|[Carpentier、Munos，ICML 2013，Toward Optimal Stratification for Stratified Monte-Carlo Integration，第 3 节](https://proceedings.mlr.press/v28/carpentier13.pdf)|用不确定性分配模拟量。将每个起手视作一层，用试采差异的波动加平滑项，再按动作优势绝对值折减。该排序是工程启发式，非理论置信界。|
|[Howard 等，Annals of Statistics 2021，Time-uniform, nonparametric, nonasymptotic confidence sequences，定理 4](https://arxiv.org/pdf/1810.08240)|反复查看数据后停止需考虑时间一致覆盖。此处预定只看一次试采，后续独立标签和固定终点验证，不用普通区间作序贯停止。|

## 事先锁定的比较

复用 Branch12 训练起手 256 个。两组均以头两个世界作试采，训练标签不含它们。均匀组每手再用 4 个世界。序贯组按试采两次的六维标准化差异向量距离，优先补采前 128 手，每手再用 6 个世界，其余用 2 个。每组预算均为 1536 个配对世界。保留均匀全 6 个标签对照衡量丢弃试采的成本。另取 384 个独立新起手，各 4 个世界。主比较每组按评分选 96 个起手，辅以正分决策。按起手配对重采样，统计高价值丢失及新增、自责本金、含马自责、供牌和净分。未改善胡牌本金、直接本金、高价值净变化及零差异预测基线时不晋级。仅限庄家首打。
