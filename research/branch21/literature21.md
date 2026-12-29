# Branch21 阅读与预设

[Oberst 与 Sontag，ICML 2019，Counterfactual Off-Policy Evaluation](https://proceedings.mlr.press/v97/oberst19a/oberst19a.pdf) 参考逐轨迹配对比较及反事实识别假设。麻将引擎可直接干预，固定历史、对手暗手和未来墙的排列，不估计 Gumbel 模型。碰杠会改变摸牌归属，同墙不保证同玩家拿同牌。

[Harutyunyan 等，NeurIPS 2019，Hindsight Credit Assignment](https://proceedings.neurips.cc/paper_files/paper/2019/file/195f15384c2a79cedf293e4a847ce85c-Paper.pdf) 参考第 3 页未来状态与回报的区分，拆开支付时点，利用未来结算作监督。无法取得全部策略概率，不套用其重要性权重。责任发生在哪一轮与哪一动作可避免该责任分别检验。

[Huang 等，CoRL，PMLR 164，A Constrained Multi-Objective Reinforcement Learning Framework](https://proceedings.mlr.press/v164/huang22a/huang22a.pdf) 参考 LP3 分开处理收益与成本的思路。这里采用有限候选上的约束排序，不声称学到了整个 Pareto 前沿或具备长期约束保证。

## 实验

2048 个新自然历史，余牌 42–54 和 28–41 各半。每个历史原墙及两次剩余墙随机重排，四种策略均续到结算。首手首选或次选，后续按 RC4.1 或在自己接下来两次弃牌内首次符合条件时改一次。后续规则仅在无胡、候选分差小于 0.35、替代牌公开弃牌次数更多、不额外拆重复牌、最大潜力下降不超过 0.05 且无额外资格损失时触发。该规则是待检验的公开信息启发式，未假定它可靠防守。

冻结 Branch20 的出牌条件。用 natural18、Branch19 和 Branch20 的原墙支付序列训练新网络，confirm20 校准。单独学习当手、后续第 1–2 次、再往后及特殊责任。用延迟本金预测降低幅度，在 Branch20 合格节点中选每层前 64 个且要求预测后续本金不增，若不足就同步缩小预算。对照同预算 Branch20、Branch19、RC4.1。校准退化则保留原方案作为回退，原始输出仅作探索。主策略只改变第一次，第二次规则为独立的因子实验。

主检验为 Branch21 相对 Branch20 的延迟本金差，按历史分层整组重采样。要求区间严格低于零，总本金相对 RC4.1 不增，当手责任、供牌、高价值胡牌及马前收入无恶化。另报自然原墙、初次换牌与后续规则的交互，以及按同一首手附加后续规则的差值。多重辅助比较仅作诊断。无岭回归。
