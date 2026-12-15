"""PDH 研究代码：目标实例只验证既有环境，不安装依赖、不自动开展正式长训。"""
from __future__ import annotations

import os
import platform
import secrets
import subprocess
import sys
from pathlib import Path

from pdh_v2.table.infra_io import atomic_json, read_json, source_members
from pdh_v2.table.model1_acceptance import smoke_settings, validate_smoke_evidence
from pdh_v2.table.study_contract import StudyConfig
from pdh_v2.table.target_profiles import target_spec
from pdh_v2.training.refinement_control import utc


def make_plan(preset: str, device: str = 'cuda', target_profile: str = 'rtx5090',
              route_delta: bool = False,
              discard_response: bool = False) -> StudyConfig:
    """新根种子由系统熵产生；默认仅短流程，开发配置也不会自动执行。"""
    if preset not in {'smoke', 'development'}:
        raise ValueError('model1.invalid_preset')
    seeds = tuple(secrets.randbits(47) for _ in range(3))
    common = dict(seeds=seeds, model_revision='stable_belief_v1', device=device,
                  target_profile=target_profile, route_delta=route_delta,
                  discard_response=discard_response,
                  backend='cpp', transport='shared', workers=0,
                  fit_steps=400, fit_batch=64, learning_rate=5e-5, minibatch_decisions=2048)
    if preset == 'smoke':
        return StudyConfig(**common, **smoke_settings())
    return StudyConfig(**common, updates=20, hands_per_update=64, evaluation_hands=4096,
        evaluation_environments=64, selection_updates=(0, 5, 10, 15, 20), selection_hands=1024,
        prediction_diagnostic_hands=32, max_training_seconds=1800,
        max_evaluation_seconds=3600, smoke_only=False)


def _runtime_versions(target: dict, python_version: str, torch_version: str) -> None:
    if python_version != target['python'] or torch_version != target['torch']:
        raise ValueError(f'model1.target_environment_mismatch:Python={python_version};'
                         f'Torch={torch_version};expected={target}')


def cuda_probe(source: Path, baseline: Path, output: Path,
               target_profile: str = 'rtx5090', route_delta: bool = False,
              discard_response: bool = False) -> dict:
    """独立子进程验证实际 CUDA 前向/反向和模型状态；不写入任何研究权重。"""
    import torch

    from pdh_v2.table.checkpoints import tensor_digest
    from pdh_v2.table.data import load_baseline
    from pdh_v2.table.model import TableActorCritic
    from pdh_v2.table.process_control import validate_device
    target = target_spec(target_profile)
    _runtime_versions(target, platform.python_version(), torch.__version__)
    device = validate_device('cuda')
    name = torch.cuda.get_device_name(device)
    if target['gpu_contains'] not in name:
        raise ValueError('model1.unexpected_gpu:' + name)
    torch.set_num_threads(1)
    base = load_baseline(baseline, device).requires_grad_(False)
    mode = 'joint_delta' if route_delta else 'joint_stable'
    model = TableActorCritic.from_baseline(base, 'joint_response' if discard_response else mode)
    model.belief.requires_grad_(False)
    before = tensor_digest(model.belief_context.state_dict())
    observation = torch.zeros(2, 622, device=device)
    features = torch.rand(6, 74, device=device)
    owners = torch.tensor([0, 0, 0, 1, 1, 1], device=device)
    output_logits, _, values, state = model(observation, model.initial_state(2, device),
                                          features, owners)
    loss = output_logits.square().mean() + values.square().mean()
    loss.backward()
    if not torch.isfinite(loss) or model.fusion[-1].weight.grad is None:
        raise RuntimeError('model1.cuda_model_backward_failed')
    if state.shape != (2, 768) or before != tensor_digest(model.belief_context.state_dict()):
        raise RuntimeError('model1.cuda_context_contract_failed')
    torch.cuda.synchronize(device)
    report = dict(status='PASS', scope='cuda_model_kernel_probe_not_training_evidence',
                  target_profile=target_profile, route_delta=route_delta,
                  discard_response=discard_response,
                  python=platform.python_version(), torch=torch.__version__, gpu=name,
                  cuda_runtime=torch.version.cuda, dual_state_shape=list(state.shape),
                  frozen_context_unchanged=True, trained_model_promoted=False)
    atomic_json(output, report)
    return report


def gpu_smoke(source: Path, project: Path, output: Path | None = None,
              target_profile: str = 'rtx5090', route_delta: bool = False,
              discard_response: bool = False) -> dict:
    """读取既有显式指针并启动后台 CUDA 短流程；任何缺口保留日志后停止。"""
    from pdh_v2.table.ops_preflight import checked_request
    from pdh_v2.table.ops_runner import start
    project = project.resolve()
    baseline = project / ('evidence/v2-refinement-rc4.1/REFINE_20261003T131918636050Z/'
                          'checkpoints/candidates/d000000266137/model.pt')
    pointer = project / 'state/current_rc5_auxiliary_dataset.txt'
    dataset = Path(pointer.read_text().strip())
    registry = project / 'evidence/v2-refinement-rc5/.wall-exposures.sqlite3'
    if not dataset.is_absolute():
        raise ValueError('model1.dataset_pointer_must_be_absolute')
    source_members(source)
    if output is None:
        stamp = utc().replace(':', '').replace('-', '').replace('+0000', 'Z')
        output = project / 'evidence/v2-rc5-model1' / ('GPUCHECK_' + stamp)
    output = output.resolve()
    if not output.is_relative_to(project / 'evidence') or output.exists():
        raise ValueError('model1.validation_output_must_be_new_evidence')
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(source / 'src'), OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    commands = (
        ('cuda-probe', [sys.executable, str(source / 'tools/model1.py'), '_probe',
                        '--baseline', str(baseline), '--output', str(output / 'cuda-probe.json'),
                        '--target-profile', target_profile,
                        *(['--route-delta'] if route_delta else []),
                        *(['--discard-response'] if discard_response else [])]),
        ('build-native', [sys.executable, str(source / 'tools/build_native.py')]),
    )
    for name, command in commands:
        with (output / (name + '.log')).open('xb') as stream:
            result = subprocess.run(command, cwd=source, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=180, check=False)
        if result.returncode:
            raise RuntimeError(f'model1.{name}_failed:see:{output / (name + ".log")}')
    config = make_plan('smoke', target_profile=target_profile, route_delta=route_delta,
                       discard_response=discard_response)
    plan_path = output / 'plan.json'
    atomic_json(plan_path, config.to_dict())
    request = checked_request(source, project, baseline, dataset, registry, plan_path,
                              output / 'run', 1800)
    result = start(request)
    return dict(**result, validation=str(output),
                next_command=f'python3 tools/rc5_ops.py watch --run {output / "run"}',
                final_command=f'python3 tools/model1.py verdict --run {output / "run"}')


def verdict(run: Path) -> dict:
    """完成凭证和四臂模型控制同时通过，才报告短流程完成；不晋级。"""
    from pdh_v2.table.ops_state import status
    from pdh_v2.table.study_contract import read_config
    current = status(run)
    if current['state'] != 'completed' or current['child_alive'] or current['supervisor_alive']:
        raise ValueError('model1.run_not_completed:' + current['state'])
    config = read_config(run / 'config.json')
    report = read_json(run / 'study/report.json')
    if config.smoke_only:
        validate_smoke_evidence(config, report['hardware'], run)
    if (config.model_revision != 'stable_belief_v1' or report['status'] != 'PASS'
            or report['completed_arms'] != len(config.arms)*len(config.seeds)
            or report['completed_seeds'] != len(config.seeds) or report['deployment_promoted']):
        raise ValueError('model1.study_contract_not_met')
    keys = ('actor_tensor_exact', 'mirrored_actor_updates_exact',
            'training_trajectories_exact', 'all_opponent_trajectories_exact')
    controls = report['diagnostic_controls']
    if len(controls) != len(config.seeds) or any(
            c.get(key) is not True for c in controls for key in keys):
        raise ValueError('model1.diagnostic_control_not_passed')
    expected_scope = 'INCONCLUSIVE' if config.smoke_only else 'DEVELOPMENT_ONLY'
    hardware = report['hardware']
    if (report['scientific_status'] != expected_scope
            or hardware['executed_device'] != config.device
            or (config.device == 'cuda' and not hardware['cuda_computation_completed'])):
        raise ValueError('model1.runtime_result_identity_mismatch')
    return dict(status='PASS', model_revision=config.model_revision, **{
        k: report[k] for k in ('scientific_status', 'completed_seeds', 'completed_arms',
                              'elapsed_seconds', 'hardware', 'deployment_promoted')})
