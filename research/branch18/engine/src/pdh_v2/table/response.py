"""PDH research: bounded discard-specific evidence relative to TRAIN priors."""
import torch
from torch import Tensor, nn

from pdh_v2.game.actions import ActionKind
from pdh_v2.observation.encoder import ACTION_KIND_INDEX


class DiscardResponse(nn.Module):
    """A trainable precautionary bias. Capabilities do not imply an actual claim."""

    def __init__(self) -> None:
        super().__init__()
        # NOTE: positive initialization favors lower exposure, PPO may reverse it.
        self.gain = nn.Parameter(torch.tensor([0.24, 0.12, 0.04]))

    def forward(self, features: Tensor, owners: Tensor, belief: Tensor, prior: Tensor) -> Tensor:
        """Return a bounded logit shift for discards only. Equal priors cancel exactly."""
        p = belief.detach()[..., 9:111].reshape(-1, 3, 3, 34)
        q = prior.detach()[..., 9:111].reshape(1, 3, 3, 34)
        # NOTE: smooth rare observations and prevent one low prior dominating a decision.
        evidence = torch.log((p + 0.001) / (q + 0.001)).tanh().mean(dim=1)
        pressure = (evidence * self.gain[None, :, None]).sum(dim=1)
        tiles = features[:, 7:41]
        tiles = tiles / tiles.sum(dim=1, keepdim=True).clamp_min(1e-9)
        exposure = (pressure.index_select(0, owners) * tiles).sum(dim=1)
        discard = features[:, ACTION_KIND_INDEX[ActionKind.DISCARD]]
        return -0.35 * torch.tanh(exposure / 0.35) * discard
