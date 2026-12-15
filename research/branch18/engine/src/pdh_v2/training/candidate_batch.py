"""PDH research code: batch ragged legal candidates without per-row CUDA writes."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch
from torch import Tensor


@dataclass(frozen=True)
class CandidateLayout:
    """Indices describe legal candidates only; padding never becomes a policy action."""

    owners: Tensor
    gather: Tensor
    valid: Tensor
    selected: Tensor
    selected_flat: Tensor
    counts: Tensor

    @classmethod
    def create(cls, counts: list[int], selected: list[int], width: int,
               device: torch.device) -> CandidateLayout:
        """Build indices on CPU, avoiding a CUDA repeat_interleave size synchronization."""
        if (not counts or len(counts) != len(selected) or min(counts) < 1
                or max(counts) > width
                or any(not 0 <= action < count for action, count in zip(selected, counts))):
            raise ValueError('sequence.invalid_candidate_layout')
        sizes = torch.tensor(counts, dtype=torch.long)
        starts = torch.tensor([0, *accumulate(counts[:-1])], dtype=torch.long)
        columns = torch.arange(width)[None, :]
        valid = columns < sizes[:, None]
        # NOTE: invalid columns safely gather zero, then mask both value and gradient.
        gather = torch.where(valid, starts[:, None] + columns, 0)
        choices = torch.tensor(selected, dtype=torch.long)
        owners = torch.repeat_interleave(torch.arange(len(counts)), sizes)
        return cls(*(x.to(device) for x in (
            owners, gather, valid, choices, starts + choices, sizes)))

    def distribution_logits(self, logits: Tensor) -> Tensor:
        """Preserve flattened candidate order and its autograd mapping, masking padding."""
        return logits[self.gather].masked_fill(~self.valid, -torch.inf)

    def chosen_risk(self, risks: Tensor) -> Tensor:
        """Gather exactly the originally selected action, including forced single choices."""
        return risks.index_select(0, self.selected_flat)
