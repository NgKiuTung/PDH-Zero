"""Offline full-hand accounting for the four-arm protocol; never starts a study."""
from __future__ import annotations

import math


def budget_report(config, evaluation_hands_per_second: float | None = None,
                  hourly_price: float | None = None) -> dict:
    """Count worst-case evaluations and paired walls; optional price uses user units.

    Evaluation reuse may reduce work. Rates are supplied measurements, never
    inferred from GPU names; projected costs exclude training, AUX and storage.
    """
    if config.model_revision != 'stable_belief_v1' or not config.selection_updates:
        raise ValueError('model1.budget_requires_selection_protocol')
    if (evaluation_hands_per_second is not None and
            (not math.isfinite(evaluation_hands_per_second)
             or evaluation_hands_per_second <= 0)):
        raise ValueError('model1.invalid_evaluation_rate')
    if hourly_price is not None and (
            not math.isfinite(hourly_price) or hourly_price < 0
            or evaluation_hands_per_second is None):
        raise ValueError('model1.invalid_hourly_price_or_missing_rate')
    seeds, arms, opponents = len(config.seeds), len(config.arms), len(config.opponents)
    train = seeds * config.updates * config.hands_per_update
    selection = seeds * (arms - 1) * len(config.selection_updates) * opponents
    comparison = seeds * (arms + 1) * opponents
    selection_hands = selection * config.selection_hands
    comparison_hands = comparison * config.evaluation_hands
    total = selection_hands + comparison_hands
    result = dict(scope='offline_fixed_protocol_accounting_not_execution_evidence',
        seeds=list(config.seeds), arms=list(config.arms),
        training_hands_all_arms=arms * train,
        ppo_training_hands=(arms - 1) * train,
        diagnostic_mirror_hands=train,
        selection_hands_upper_bound=selection_hands,
        comparison_hands=comparison_hands, evaluation_hands_upper_bound=total,
        planned_starting_wall_groups=dict(training=train,
            selection=seeds * config.selection_hands // 4,
            comparison=seeds * config.evaluation_hands // 4),
        wall_count_scope='initial_walls_only_excludes_horses_and_prefetched_walls',
        pairing='same_walls_across_arms_nodes_opponents_and_four_seats',
        evaluation_reuse_may_reduce_selection=True,
        auxiliary_fit_steps=seeds * config.fit_steps,
        rate_scope='end_to_end_evaluation_complete_hands_per_second',
        scientific_status='NOT_EVALUATED', training_started=False)
    if evaluation_hands_per_second is not None:
        seconds = total / evaluation_hands_per_second
        if not math.isfinite(seconds):
            raise ValueError('model1.nonfinite_cost_projection')
        result['projection'] = dict(evaluation_hands_per_second=evaluation_hands_per_second,
            evaluation_hours=seconds / 3600,
            excluded=['training', 'auxiliary_fit', 'diagnostics', 'startup', 'storage'],
            total_job_hours=None, fixed_rate_assumption=True)
        if hourly_price is not None:
            cost = seconds / 3600 * hourly_price
            if not math.isfinite(cost):
                raise ValueError('model1.nonfinite_cost_projection')
            result['projection'].update(hourly_price=hourly_price,
                evaluation_cost_in_supplied_price_units=cost)
    return result
