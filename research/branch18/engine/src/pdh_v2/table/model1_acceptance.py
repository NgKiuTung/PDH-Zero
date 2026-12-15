"""Cross-check fixed smoke protocol and recorded target receipts; no GPU execution."""
from __future__ import annotations

from pdh_v2.table.infra_io import read_json
from pdh_v2.table.target_profiles import target_spec


def smoke_settings() -> dict:
    """One source for the finite engineering budget; these are not scientific gates."""
    return dict(updates=2, hands_per_update=8, evaluation_hands=8,
        evaluation_environments=8, selection_updates=(0, 1, 2), selection_hands=8,
        prediction_diagnostic_hands=4, max_training_seconds=600,
        max_evaluation_seconds=600, smoke_only=True)


def validate_smoke_evidence(config, hardware: dict, run) -> None:
    """Reject reduced protocols and mismatched CUDA receipts before declaring PASS.

    CPU fixtures remain explicitly CPU. Metadata agreement is not authentication
    of hardware; target acceptance still requires actual trusted execution logs.
    """
    expected = dict(smoke_settings(), fit_steps=400, fit_batch=64,
                    workers=0, backend='cpp', transport='shared',
                    learning_rate=5e-5, minibatch_decisions=2048)
    if len(config.seeds) != 3 or any(
            getattr(config, key) != value for key, value in expected.items()):
        raise ValueError('model1.smoke_budget_mismatch')
    if config.device != 'cuda':
        return
    target = target_spec(config.target_profile)
    if (hardware.get('python') != target['python']
            or hardware.get('torch') != target['torch']):
        raise ValueError('model1.target_environment_mismatch')
    if (target['gpu_contains'] not in hardware.get('gpu_name', '')
            or hardware.get('cuda_computation_completed') is not True
            or (config.target_profile == 'rtx5090'
                and hardware.get('target_5090_tested') is not True)
            or (config.target_profile == 'rtx4080-super'
                and hardware.get('target_5090_tested') is not False)):
        raise ValueError('model1.target_hardware_mismatch')
    probe = read_json(run.parent / 'cuda-probe.json')
    if probe.get('target_profile', 'rtx5090') != config.target_profile:
        raise ValueError('model1.cuda_probe_profile_mismatch')
    if (probe.get('discard_response', False) is not config.discard_response
            or probe.get('route_delta', False) is not config.route_delta
            or probe.get('status') != 'PASS'
            or probe.get('python') != hardware['python']
            or probe.get('torch') != hardware['torch']
            or probe.get('gpu') != hardware['gpu_name']
            or probe.get('dual_state_shape') != [2, 768]
            or probe.get('frozen_context_unchanged') is not True):
        raise ValueError('model1.cuda_probe_mismatch')
