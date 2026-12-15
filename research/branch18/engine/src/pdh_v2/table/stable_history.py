"""PDH 研究代码：固定公开历史编码，不从私有牌谱或全局缓存恢复状态。"""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn


class FrozenPublicHistory(nn.Module):
    """每手每座位的状态由调用方持有；参数复制自已核验的 rc4.1 基线。"""

    def __init__(self, encoder: nn.Module, memory: nn.Module) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(encoder)
        self.memory = copy.deepcopy(memory)
        self.requires_grad_(False)

    def copy_baseline(self, baseline: nn.Module) -> None:
        """仅复制公开观察编码器和 GRU，不能读取规则或暗牌对象。"""
        self.encoder.load_state_dict(baseline.observation_encoder.state_dict(), strict=True)
        self.memory.load_state_dict(baseline.memory.state_dict(), strict=True)
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, observation: Tensor, hidden: Tensor) -> Tensor:
        """固定参数仍随合法观察更新状态；冻结参数不等于冻结局内历史。"""
        return self.memory(self.encoder(observation.detach()), hidden.detach())