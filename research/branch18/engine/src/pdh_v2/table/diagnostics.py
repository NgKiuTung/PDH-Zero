"""Post-freeze, read-only prediction diagnostics on complete evaluation trajectories."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import torch

from pdh_v2.table.checkpoints import tensor_digest
from pdh_v2.table.data import infer, records, replay_views
from pdh_v2.table.labels import state_targets, future_behavior
from pdh_v2.table.prediction_metrics import evaluation_report
from pdh_v2.training.refinement_control import atomic_json
from pdh_v2.training.events import JsonlWriter


def diagnose_replays(model, replay: Path, output: Path, prior: torch.Tensor,
                     hands: int = 4, stride: int = 16, *, candidate_only: bool = False):
    """No optimizer or training dataset writes; labels remain separate from all Actor calls."""
    before = tensor_digest(model.state_dict())
    device = next(model.parameters()).device
    raws, targets, masks, closed = [], [], [], []
    completed = actions = 0
    effects, effect_writer = [], None
    if candidate_only:
        effect_writer = JsonlWriter(output.with_name('decision-effects.jsonl'))
    candidate_rows = None
    if candidate_only:
        with replay.with_name('results.jsonl').open() as stream:
            candidate_rows = [json.loads(line) for _, line in zip(range(hands), stream)]
        if len(candidate_rows) != hands:
            raise ValueError('model1.prediction_results_incomplete')
    for row in records(replay, hands):
        seat = None
        if candidate_rows is not None:
            result = candidate_rows[completed]
            if result['state_sha256'] != row['transcript']['state_sha256']:
                raise ValueError('model1.prediction_record_mismatch')
            seat = result['candidate_seat']
        hidden = [model.initial_state(1, device) for _ in range(4)]
        behavior, pending = [], []
        observer_decisions = 0
        for index, session, view in replay_views(row):
            behavior.append({**row['transcript']['actions'][index], 'choices': len(view.actions)})
            if seat is not None and view.player != seat:
                continue
            previous_hidden = hidden[view.player]
            _, state = infer(model, view, previous_hidden, device)
            hidden[view.player] = state
            actions += 1
            sampling_index = observer_decisions if candidate_only else index
            observer_decisions += 1
            if sampling_index % stride:
                continue
            if candidate_only and len(view.actions) > 1:
                from pdh_v2.table.model1_diagnostics import public_decision_effect
                effect = public_decision_effect(model, view, previous_hidden, state)
                effect.update(record_index=completed, action_index=index)
                effect_writer.write(effect)
                effects.append((effect['argmax_changed'], effect['total_variation']))
            obs = torch.as_tensor(np.asarray(view.observation), dtype=torch.float32,
                                  device=device).unsqueeze(0)
            with torch.no_grad():
                history = model.belief_history(state) if hasattr(model, 'belief_history') else state
                raws.append(model.belief(obs, history).cpu())
            target, mask = state_targets(session, view.player)
            pending.append((target, mask, index, view.player))
            targets.append(target)
            masks.append(mask)
            closed.append([not session.current_hand.players[(view.player+k) % 4].melds
                           for k in (1, 2, 3)])
        for target, mask, index, observer in pending:
            future_behavior(target, mask, tuple(behavior), index, observer)
        completed += 1
    if not raws or tensor_digest(model.state_dict()) != before:
        raise RuntimeError('rc5.diagnostic_mutated_or_empty')
    metrics = evaluation_report(torch.cat(raws), torch.from_numpy(np.stack(targets)),
        torch.from_numpy(np.stack(masks)), torch.tensor(closed), prior.cpu())
    report = dict(status='PASS', complete_hands=completed, action_events=actions,
                  snapshots=len(raws), per_relative_seat=metrics,
                  role='exposed_development_diagnostics_no_training_no_selection',
                  actor_before_sha256=before, actor_after_sha256=before)
    if candidate_only:
        report.update(observer_scope='candidate_seat_only',
                      sampling='first_complete_records_not_representative_population',
                      behavior_prediction_scope='observed_opponent_policy_not_counterfactual',
                      decision_effect=dict(nonforced_snapshots=len(effects),
                          argmax_changes=sum(row[0] for row in effects),
                          mean_total_variation=sum(row[1] for row in effects)/max(1, len(effects)),
                          trace='decision-effects.jsonl', causal_strength_claim=False))
    atomic_json(output, report)
    return report