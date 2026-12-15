"""PDH 研究代码：四臂模型实验，先冻结全部候选选择，再读取比较用新墙。"""
from __future__ import annotations

from pathlib import Path

import torch

from pdh_v2.table.checkpoints import load_candidate, tensor_digest
from pdh_v2.table.diagnostics import diagnose_replays
from pdh_v2.table.fit import fit_belief
from pdh_v2.table.infra_io import atomic_json, confined, digest
from pdh_v2.table.model1_selection import select_checkpoint, verify_selection
from pdh_v2.table.study_contract import check_identity, derived_seed
from pdh_v2.table.study_evaluation import compare_conditions, decision_record, evaluate_conditions
from pdh_v2.table.study_results import write_reference, write_trial
from pdh_v2.table.study_training import mirror_diagnostic_arm, train_arm
from pdh_v2.table.trajectory_checks import compare_evaluation, compare_training


def _load(path: Path, device):
    with torch.random.fork_rng(devices=[]):
        return load_candidate(path, device)[0]


def _inherit_selection(arm: Path, original: dict) -> tuple[Path, dict]:
    update = original['selected_update']
    relative = ('candidates/initial.pt' if update == 0 else
                f'candidates/update-{update:04d}-mirrored.pt')
    candidate = confined(arm, relative)
    receipt = dict(schema='model1-selection-mirror-v1', selected_update=update,
                   selected_checkpoint=relative, selected_sha256=digest(candidate),
                   source_baseline_selected_sha256=original['selected_sha256'],
                   independent_selection=False, comparison_data_used=False)
    atomic_json(arm / 'selection/report.json', receipt)
    atomic_json(arm / 'selection/seal.json',
                {'report_sha256': digest(arm / 'selection/report.json')})
    return candidate, receipt


def _prepare_arms(baseline, belief, config, seed, run, store, owner, progress) -> dict:
    prepared = {}
    for mode in config.arms:
        arm = run / mode
        if mode == 'diagnostic':
            model, path, training = mirror_diagnostic_arm(baseline, belief, config, seed,
                arm, store, owner, run / 'baseline', prepared['baseline']['training'], progress)
        else:
            model, path, training = train_arm(baseline, belief, config, seed, mode,
                                             arm, store, owner, progress)
        del model
        selection = None
        if config.selection_updates:
            if mode == 'diagnostic':
                path, selection = _inherit_selection(arm, prepared['baseline']['selection'])
            else:
                path, selection = select_checkpoint(baseline, config, seed, arm, training,
                                                     store, owner, mode, progress)
        prepared[mode] = dict(checkpoint=str(path.relative_to(run)),
                              checkpoint_sha256=digest(path), training=training,
                              selection=selection)
    # NOTE: 此文件写入之后才允许任何 Comparison-Dev 调用；无自动重选路径。
    atomic_json(run / 'selection-set.json', {
        'candidates': {k: {f: v[f] for f in ('checkpoint', 'checkpoint_sha256')}
                       for k, v in prepared.items()}, 'comparison_data_used': False})
    return prepared


def _control(run, config, actor_digest, baseline_digest, training) -> dict:
    result = dict(actor_tensor_exact=actor_digest == baseline_digest,
                  mirrored_actor_updates_exact=all(r['actor_tensor_exact']
                                                   for r in training['updates']),
                  training_trajectories_exact=compare_training(
                      run / 'baseline/hands.jsonl.gz', run / 'diagnostic/hands.jsonl.gz',
                      config.updates * config.hands_per_update),
                  all_opponent_trajectories_exact=all(compare_evaluation(
                      run / 'baseline/evaluation' / o, run / 'diagnostic/evaluation' / o,
                      config.evaluation_hands) for o in config.opponents))
    if not all(result.values()):
        raise RuntimeError('rc5.diagnostic_control_changed_policy')
    return result


def run_seed(root, baseline, dataset, config, seed, output, store, manifest, events,
             progress) -> list[dict]:
    """全部臂同初始化和优化预算；diagnostic 只采样/镜像，不计作 PPO 算法。"""
    run = output / f'seed-{seed}'
    run.mkdir()
    owner, device = manifest['study_id'], next(baseline.parameters()).device
    check_identity(root, manifest['protected_source'])
    progress.stage('auxiliary_fit', seed=seed, steps_target=config.fit_steps)
    fit_belief(dataset, run / 'auxiliary', derived_seed(seed, 'auxiliary-fit'),
               config.fit_steps, config.fit_batch, device, progress)
    belief = run / 'auxiliary/belief.pt'
    prepared = _prepare_arms(baseline, belief, config, seed, run, store, owner, progress)
    selection_sha = digest(run / 'selection-set.json')
    check_identity(root, manifest['protected_source'])
    reference, reference_summary = evaluate_conditions(baseline, baseline, config, seed,
        run / 'frozen_reference', store, owner, 'frozen_reference', progress)
    atomic_json(run / 'frozen_reference.json', reference_summary)
    write_reference(output, seed, config.opponents, manifest['baseline_sha256'])
    evaluated, trials, baseline_digest = {}, [], None
    for mode in config.arms:
        arm, item = run / mode, prepared[mode]
        if item['selection'] is not None:
            verify_selection(arm, item['selection'])
        candidate = confined(run, item['checkpoint'])
        if digest(candidate) != item['checkpoint_sha256']:
            raise ValueError('model1.candidate_changed_after_selection')
        model = _load(candidate, device)
        rows, summaries = evaluate_conditions(model, baseline, config, seed,
            arm / 'evaluation', store, owner, mode, progress)
        evaluated[mode] = rows
        actor_digest = tensor_digest({k: model.state_dict()[k] for k in baseline.state_dict()})
        if mode == 'baseline':
            baseline_digest = actor_digest
        control = (_control(run, config, actor_digest, baseline_digest, item['training'])
                   if mode == 'diagnostic' else None)
        controlled = compare_conditions(evaluated['baseline'], rows, config)
        prior = (compare_conditions(evaluated['prior_joint'], rows, config)
                 if mode == 'joint' else None)
        required = dict(controlled)
        if prior is not None:
            required.update({f'prior_joint:{k}': v for k, v in prior.items()})
        decision = decision_record(config, required, candidate.relative_to(output),
                                   manifest['rollback'])
        if mode == 'joint':
            progress.stage('prediction_diagnostics', seed=seed, mode=mode)
            for opponent in config.opponents:
                diagnose_replays(model, arm / 'evaluation' / opponent / 'hands.jsonl.gz',
                    arm / 'evaluation' / opponent / 'prediction-diagnostics.json',
                    model.belief.prior,
                    hands=min(config.prediction_diagnostic_hands, config.evaluation_hands),
                    candidate_only=True)
        report = dict(seed=seed, mode=mode, checkpoint=str(candidate.relative_to(output)),
            checkpoint_sha256=digest(candidate), training=item['training'],
            selection=item['selection'],
            comparisons=compare_conditions(reference, rows, config), summaries=summaries,
            versus_same_budget_original=controlled, versus_same_architecture_prior=prior,
            decision=decision, diagnostic_control=control,
            fit_report_sha256=digest(run / 'auxiliary/report.json'))
        if item['selection'] is not None:
            verify_selection(arm, item['selection'])
        if selection_sha != digest(run / 'selection-set.json'):
            raise ValueError('model1.selection_set_changed')
        atomic_json(arm / 'trial.json', report)
        check_identity(root, manifest['protected_source'])
        write_trial(output, report, events)
        progress.event('trial_finished', seed=seed, mode=mode, decision=decision['status'])
        trials.append(report)
        del model
    return trials