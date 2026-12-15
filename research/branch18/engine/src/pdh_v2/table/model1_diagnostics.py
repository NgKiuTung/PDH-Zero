"""PDH 研究代码：只读呈现自身路线与对手信号的决策影响，不作因果收益主张。"""
from __future__ import annotations

import numpy as np
import torch

from pdh_v2.policy import CandidateActorCritic


@torch.no_grad()
def public_decision_effect(model, view, previous_hidden, state) -> dict:
    """同一合法观察下替换为 TRAIN 先验；不是未知牌墙上的反事实续局。"""
    device = next(model.parameters()).device
    obs = torch.as_tensor(np.asarray(view.observation), dtype=torch.float32, device=device)[None]
    features = torch.as_tensor(np.asarray(view.action_features), dtype=torch.float32, device=device)
    owners = torch.zeros(len(view.actions), dtype=torch.long, device=device)
    base, _, _, _ = CandidateActorCritic.forward_step(model, obs,
        previous_hidden[..., :model.config.hidden_size], features, owners)
    forecast = model.belief.forecast(obs, model.belief_history(state))
    prior = model.belief.prior[None]
    dynamic = model.residual(obs, features, owners, forecast)
    static = model.residual(obs, features, owners, prior)
    actual_logits, prior_logits = base + dynamic, base + static
    probabilities, prior_probabilities = actual_logits.softmax(-1), prior_logits.softmax(-1)
    return dict(player=view.player, actions=[a.kind.value for a in view.actions],
        tiles=[list(a.tiles) for a in view.actions],
        own_routes=obs[0, 572:580].cpu().tolist(),
        own_after_routes=features[:, 46:54].cpu().tolist(),
        relative_opponent_routes=forecast[0, :, :8].cpu().tolist(),
        relative_opponent_ready=forecast[0, :, 8].cpu().tolist(),
        qualified_channels_per_seat=model.belief.qualified.sum(-1).cpu().tolist(),
        learned_residual=dynamic.cpu().tolist(), prior_residual=static.cpu().tolist(),
        probability=probabilities.cpu().tolist(),
        prior_probability=prior_probabilities.cpu().tolist(),
        argmax_changed=bool(actual_logits.argmax() != prior_logits.argmax()),
        total_variation=float((probabilities - prior_probabilities).abs().sum() / 2))