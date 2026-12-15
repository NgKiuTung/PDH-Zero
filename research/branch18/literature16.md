# Branch16 开工前文献与预设

|原文|应用及边界|
|---|---|
|[Efficient Nested Simulation for Estimating the Variance of a Conditional Expectation，Operations Research 2011](https://users.iems.northwestern.edu/~apley/papers/2011%2C%20Efficient%20Nested%20Simulation.pdf)|按起手分组。组均值样本方差减平均组内方差除以续局数，估计起手间真实差异。保留负估计，不把估计量截零后宣称存在信号。|
|[Would I have gotten that reward?，NeurIPS 2023，第 3 节](https://proceedings.neurips.cc/paper_files/paper/2023/file/d8bd445c2abe1343cce0e14b361b2fb3-Paper-Conference.pdf)|按奖励结果做反事实比较。共享牌墙，改变一次弃牌，固定后续策略。拆分自责本金、普通分担、机会和供牌。没有估计 COCOA 的策略梯度，不把后续供牌关联当中介因果效应。|
|[An improved estimator of Variance Explained in the presence of noise，NeurIPS 2008，第 2 节](https://proceedings.neurips.cc/paper_files/paper/2008/file/2ab56412b1163ee131e1246da0955bd1-Paper.pdf)|重复观测扣除噪声，独立验证避免训练拟合偏差。分母接近零时不报解释率。相对恒零预测的理论可降均方误差为条件均值平方的期望，估计时对不同世界乘积取平均。|

新验证固定 256 个庄家首打起手，每手 16 个独立重采的隐藏世界。预先拆成前后各 8 个，报告每半 2、4、8 个世界时同向、反向、持平及只在前半挑动作的后半收益。训练复用 Branch12 两组及 Branch13、14、15 首批旧起手，共 1920 手，Branch15 复核组 512 手只用于校准。主候选为神经事件和方向分解加校准。比较恒零和未校准网络，按起手配对重采样。仅在预测可信且高价值和自责均未退步时考虑晋级。遵照用户要求，不用岭回归。
