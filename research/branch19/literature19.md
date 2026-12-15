# Branch19 阅读和预设

[Burges 等，NeurIPS 2006](https://proceedings.neurips.cc/paper_files/paper/2006/file/af44c4c56f385c43f2529f9b1b018f6a-Paper.pdf) 第五节按同一查询的候选对训练排序。在既有供牌概率和攻防头上增加仅供牌不同的成对 logistic 损失，保持训练数据、结构、随机种子一致。主检验为 4096 个全新自然节点中供牌结果不同者的方向正确率与冻结 Branch18 的配对差。另报概率 Brier。

[Geifman 与 El-Yaniv，ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) 参考风险与覆盖率的权衡。离线固定换牌预算 512，比较旧版、仅成对供牌、加入保护与攻防排序后的结果，附 256 次敏感性分析。另报无需批次排名的正向规则。保护沿用 Branch18。高价值、马前收入、直接责任本金、供牌均需检查。未明确改善方向且兼顾攻防则不晋级。

[Foerster 等，ICML 2019](https://proceedings.mlr.press/v97/foerster19a/foerster19a.pdf) 动作可提供私有信息。用旧扰动组历史动作一致次数构造简化似然，比较均匀和加权估计对原始供牌的误差，报告有效样本数。扰动依赖原暗手，只做离线敏感性检查，不作为模型输入。
