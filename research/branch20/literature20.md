# Branch20 预设与文献

[Achiam 等，ICML 2017，Constrained Policy Optimization，第 2 节](https://proceedings.mlr.press/v70/achiam17a/achiam17a.pdf) 分离回报与代价。这里采用一次弃牌的预测约束，不能套用长期策略的理论保证。

[Shwartz-Ziv 等，NeurIPS 2023，Simplifying Neural Network Training Under Class Imbalance，摘要和引言](https://proceedings.neurips.cc/paper_files/paper/2023/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf) 类别不平衡下先检验基础训练设置。使用自然比例、独立小网络、轻度标签平滑、独立校准，比较直接事件和金额两个目标。论文的分类表现不能外推到麻将本金。

[Hatt 等，PMLR 180，潜在结果与稳健策略](https://proceedings.mlr.press/v180/hatt22a/hatt22a.pdf) 人群变化会影响策略价值。本轮按剩余牌数和对手副露检查效果。仅在固定 RC4.1 续局、同墙两动作的模拟分布下解释，不声称分布外保证。

## 锁定方案

旧 Branch8–10、natural18、Branch19 自然节点用于训练，Branch11 校准。全新 4096 个自然中盘节点，剔除既往牌墙，检查指定座位可见起手不跨集。先锁定动作再复演。延用 Branch19 风险为基准，不使用岭回归。主策略按预测直接本金降幅从大到小选择，排除供牌概率增加、明显不利高价值机会和额外结构破坏。高价值机会保护用校准集预测损失的第 75 百分位与零的较大值。仅保留预测本金下降的节点。对照同预算的纯供牌、纯本金及去掉高价值保护。上限 512，补充 256；揭示实际覆盖数。另报可单手执行的全过筛策略。

主检验为相对 RC4.1 直接本金差，按历史重采样 10000 次，冻结选中集合，另报相对 Branch19 差异。若本金区间未明确下降、或高价值次数及马前收入减少、或实际供牌上升，不晋级。高价值丢失与新增、责任马分、普通分担及供牌后路线和获胜分开检查。
