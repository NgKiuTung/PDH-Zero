# Branch17 开工前阅读和预设

|原文|方法与边界|
|---|---|
|[Gilpin 与 Sandholm，AAAI 2008，Expectation-Based Versus Potential-Aware Automated Abstraction](https://www.cs.cmu.edu/~sandholm/expectation-basedVsPotential-Aware.AAAI08.pdf)|当前强度接近时仍要区分发展潜力。按候选造成的可见路线资格损失及最大潜力差分层，不套用扑克规则。|
|[Hu 等，ICML 2021，Off-Belief Learning，第 4.1 节](https://proceedings.mlr.press/v139/hu21c/hu21c.pdf)|历史动作与此前策略约束隐藏状态。固定真实前缀及各家暗手，只置换未摸墙段。每个自然历史仅一个对手暗手样本，不能将续局一致性解释为仅靠可见信息的预测上限。|
|[Athey 与 Imbens，PNAS 2016，Recursive partitioning for heterogeneous causal effects](https://pmc.ncbi.nlm.nih.gov/articles/PMC4941430/)|划分与估计分离。预先固定分层，在独立起始局上观察两个潜在结果。估计冻结续局策略下单步换牌的条件平均差异，不把供牌关联解释为独立因果作用。|
|[Suphx，作者预印本，第 2.2 节](https://arxiv.org/pdf/2003.13590)|补充参考手牌、公开副露及前瞻特征，不引入日麻计分。|

## 锁定设计

取 RC4.1 在剩余 28 至 54 张时指定座位的第一个无胡、前两种弃牌分差小于 0.35 的节点。384 个新历史，各 8 个重排世界，拆为 4+4。分层优先判定两动作资格损失向量不同，其次为最大路线潜力差至少 0.05，其余为接近组。另报对手副露情况。训练与校准用历史中盘的独立牌墙，冻结后验证。主指标为六项标准化差值对恒零的均方误差差，另比训练均值。按单手正分及离线前四分之一诊断，保护组拦截资格损失更大的替代弃牌。分开衡量高价值过线、本金、马分、普通分担、实际供牌。按历史分组重采样。未明确改善预测且保持攻防平衡不晋级。不用岭回归。
