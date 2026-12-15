"""PDH 研究代码：只读复算完整 study；历史结果和模型选择绝不回写。"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from pdh_v2.table.infra_io import confined, digest, read_json
from pdh_v2.table.trajectory_checks import (
    compare_evaluation, compare_training, evaluation_index, json_rows, training_index,
)


def _candidate(path: Path) -> None:
    receipt = read_json(path.with_suffix(".json"))
    sidecar = path.with_suffix(".pt.sha256").read_text().split()[0]
    if digest(path) != sidecar or sidecar != receipt["checkpoint_sha256"]:
        raise ValueError(f"rc5.candidate_hash_mismatch:{path.name}")


def _training(arm: Path, config: dict, mode: str) -> dict:
    report = read_json(arm / "report.json")
    updates = list(json_rows(arm / "updates.jsonl"))
    if updates != report["updates"] or len(updates) != config["updates"]:
        raise ValueError("rc5.training_update_records_mismatch")
    hands = config["updates"] * config["hands_per_update"]
    index = training_index(arm / "hands.jsonl.gz", hands)
    count = Counter(k[0] for k in index)
    current = "candidates/initial.pt"
    for number, row in enumerate(updates, 1):
        if (row["update"] != number or row["hands"] != config["hands_per_update"]
                or count[number] != row["hands"]):
            raise ValueError("rc5.training_update_budget_mismatch")
        proposal = confined(arm, row["proposal"])
        _candidate(proposal)
        if mode == "diagnostic" or row["update_accepted"]:
            current = row["proposal"]
        if row["effective_checkpoint"] != current:
            raise ValueError("rc5.effective_checkpoint_chain_mismatch")
    _candidate(confined(arm, "candidates/initial.pt"))
    if (report["effective_checkpoint"] != current or report["complete_hands"] != hands
            or report["learner_decisions"] != sum(x["learner_decisions"] for x in updates)):
        raise ValueError("rc5.training_report_mismatch")
    return report


def _equivalent(saved, actual) -> bool:
    if isinstance(saved, dict) and isinstance(actual, dict):
        return saved.keys() == actual.keys() and all(
            _equivalent(saved[k], actual[k]) for k in saved)
    if isinstance(saved, list) and isinstance(actual, list):
        return len(saved) == len(actual) and all(
            _equivalent(a, b) for a, b in zip(saved, actual))
    if isinstance(saved, (int, float)) and isinstance(actual, (int, float)):
        return abs(saved - actual) <= 1e-12
    return saved == actual


def _seed_audit(study: Path, seed: int, config: dict) -> dict:
    import torch
    from pdh_v2.table.checkpoints import load_candidate, tensor_digest
    from pdh_v2.table.study_contract import StudyConfig
    from pdh_v2.table.study_evaluation import compare_conditions, decision_record
    run, evaluations, trials = study / f"seed-{seed}", {}, {}
    settings = StudyConfig(**config)
    for mode in ('frozen_reference', *settings.arms):
        folder = run / mode if mode == "frozen_reference" else run / mode / "evaluation"
        evaluations[mode] = {}
        for opponent in config["opponents"]:
            directory = folder / opponent
            evaluation_index(directory, config["evaluation_hands"])
            summary = read_json(directory / "summary.json")
            if digest(directory / "results.jsonl") != summary["results_sha256"]:
                raise ValueError("rc5.evaluation_summary_hash_mismatch")
            evaluations[mode][opponent] = list(json_rows(directory / "results.jsonl"))
        if mode != "frozen_reference":
            training = _training(run / mode, config, mode)
            trials[mode] = read_json(run / mode / "trial.json")
            if training != trials[mode]["training"]:
                raise ValueError("rc5.trial_training_mismatch")
            final = confined(study, trials[mode]["checkpoint"])
            selected = trials[mode].get('selection')
            expected_path = training['effective_checkpoint']
            if selected is not None:
                from pdh_v2.table.model1_audit import audit_mirror_selection, audit_selection
                if mode == 'diagnostic':
                    audit_mirror_selection(run / mode, selected, trials['baseline']['selection'])
                else:
                    audit_selection(run / mode, training, selected, settings, _equivalent)
                expected_path = selected['selected_checkpoint']
            if final != confined(run / mode, expected_path):
                raise ValueError("rc5.trial_checkpoint_path_mismatch")
            if digest(final) != trials[mode]["checkpoint_sha256"]:
                raise ValueError("rc5.trial_checkpoint_hash_mismatch")
    hands = config["updates"] * config["hands_per_update"]
    if not compare_training(run / "baseline/hands.jsonl.gz",
                            run / "diagnostic/hands.jsonl.gz", hands):
        raise ValueError("rc5.diagnostic_training_trajectory_mismatch")
    for opponent in config["opponents"]:
        if not compare_evaluation(run / "baseline/evaluation" / opponent,
                                  run / "diagnostic/evaluation" / opponent,
                                  config["evaluation_hands"]):
            raise ValueError("rc5.diagnostic_evaluation_trajectory_mismatch")
    actors = []
    for mode in ("baseline", "diagnostic"):
        model, _ = load_candidate(confined(study, trials[mode]["checkpoint"]),
                                  torch.device("cpu"))
        state = {k: v for k, v in model.state_dict().items()
                 if not k.startswith(("belief.", "fusion."))}
        actors.append(tensor_digest(state))
        del model
    if actors[0] != actors[1]:
        raise ValueError("rc5.diagnostic_actor_mismatch")
    for mode, trial in trials.items():
        for key, reference in (("comparisons", "frozen_reference"),
                               ("versus_same_budget_original", "baseline")):
            fresh = compare_conditions(evaluations[reference], evaluations[mode], settings)
            if not _equivalent(trial[key], fresh):
                raise ValueError(f"rc5.saved_comparison_mismatch:{mode}:{key}")
        required = dict(trial['versus_same_budget_original'])
        if settings.model_revision == 'stable_belief_v1' and mode == 'joint':
            prior = compare_conditions(evaluations['prior_joint'], evaluations['joint'], settings)
            if not _equivalent(trial['versus_same_architecture_prior'], prior):
                raise ValueError('model1.saved_prior_comparison_mismatch')
            required.update({f'prior_joint:{k}': v for k, v in prior.items()})
        decision = decision_record(settings, required,
                                   Path(trial["checkpoint"]), {})
        if decision["status"] != trial["decision"]["status"]:
            raise ValueError("rc5.saved_decision_mismatch")
    return dict(seed=seed, training_hands_per_arm=hands, complete_trajectories_exact=True,
                final_actor_exact=True, comparisons_recomputed=True,
                joint_decision=trials["joint"]["decision"]["status"])


def audit_study(study: Path, output: Path) -> dict:
    """复算旧 study，不产生牌墙、不改登记库；输出必须在源实验之外。"""
    study, output = study.resolve(), output.resolve()
    if output.is_relative_to(study.parent) or output.exists():
        raise ValueError("rc5.audit_output_must_be_new_and_outside_source_experiment")
    manifest, report = read_json(study / "manifest.json"), read_json(study / "report.json")
    config = manifest["config"]
    from pdh_v2.table.study_contract import StudyConfig
    arm_count = len(StudyConfig(**config).arms)
    if (report["status"] != "PASS" or report["completed_seeds"] != len(config["seeds"])
            or report["completed_arms"] != arm_count * len(config["seeds"])):
        raise ValueError("rc5.study_not_complete")
    before = {str(p.relative_to(study)): digest(p) for p in study.rglob("*") if p.is_file()}
    seeds = [_seed_audit(study, seed, config) for seed in config["seeds"]]
    after = {str(p.relative_to(study)): digest(p) for p in study.rglob("*") if p.is_file()}
    if before != after:
        raise ValueError("rc5.source_changed_during_audit")
    result = dict(status="PASS", scope="read_only_record_consistency_and_paired_recomputation",
                  source_manifest_sha256=before["manifest.json"], seeds=seeds,
                  source_unmodified=True, full_rules_reexecuted=False,
                  fresh_walls_generated=False, model_promoted=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return result
