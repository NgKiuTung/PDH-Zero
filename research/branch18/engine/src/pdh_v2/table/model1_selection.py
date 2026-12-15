"""PDH 研究代码：只用 Selection-Dev 选择已接受候选，最终比较墙不参与选择。"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from pdh_v2.table.checkpoints import load_candidate
from pdh_v2.table.infra_io import atomic_json, confined, digest, read_json
from pdh_v2.table.study_evaluation import compare_conditions, evaluate_conditions


def selection_rule() -> dict:
    """阈值只有版本资源一个来源；实际配置由受保护源码身份锁定。"""
    path = Path(__file__).parents[1] / 'resources/model1.json'
    return read_json(path)['selection_rule']


def candidate_nodes(training: dict, nodes: tuple[int, ...]) -> list[tuple[int, str]]:
    """节点指向当时已接受状态；被拒绝提案不可借文件存在进入候选集。"""
    result = [(0, 'candidates/initial.pt')]
    current = result[0][1]
    for update, row in enumerate(training['updates'], 1):
        if row['update'] != update:
            raise ValueError('model1.unordered_training_updates')
        if row['update_accepted']:
            current = row['proposal']
        if row['effective_checkpoint'] != current:
            raise ValueError('model1.invalid_effective_checkpoint_chain')
        if update in nodes:
            result.append((update, current))
    if tuple(number for number, _ in result) != tuple(nodes):
        raise ValueError('model1.selection_node_not_completed')
    return result


def choose_candidate(records: list[dict], rule: dict) -> dict:
    """初始候选兜底；收益阈值相对初始，不把无显著退化当作证明安全。"""
    if not records or records[0]['update'] != 0:
        raise ValueError('model1.selection_initial_missing')
    eligible = []
    for record in records[1:]:
        comparisons = list(record['comparisons'].values())
        gains = [c['comparison']['score']['delta'] for c in comparisons]
        numbers = [c['comparison'][key]['delta'] for c in comparisons
                   for key in ('score', 'point_shoot', 'cvar_5')]
        if (len(gains) != 3 or any(not math.isfinite(x) for x in numbers)
                or any(c['raw_development_gate'] not in {'PASS', 'INCONCLUSIVE', 'REGRESSION'}
                       for c in comparisons)):
            raise ValueError('model1.invalid_selection_metrics')
        safe = all(c['raw_development_gate'] != 'REGRESSION'
                   and c['comparison']['point_shoot']['delta'] <=
                       rule['maximum_pointshoot_increase']
                   and c['comparison']['cvar_5']['delta'] >= -rule['maximum_cvar5_drop']
                   for c in comparisons)
        mean = sum(gains) / len(gains)
        if safe and mean >= rule['minimum_gain']:
            eligible.append((mean, -record['update'], record))
    return max(eligible, key=lambda item: item[:2])[2] if eligible else records[0]


def select_checkpoint(baseline, config, seed: int, arm: Path, training: dict,
                      store, owner: str, mode: str, progress) -> tuple[Path, dict]:
    """在训练完成后、任何 Comparison-Dev 之前一次性写不可重选凭证。"""
    output = arm / 'selection'
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    device = next(baseline.parameters()).device
    nodes = candidate_nodes(training, tuple(config.selection_updates))
    records, evaluated, reference = [], {}, None
    for update, relative in nodes:
        path = confined(arm, relative)
        if relative in evaluated:
            original = evaluated[relative]
            record = {**original, 'update': update, 'reused_from_update': original['update']}
        else:
            # NOTE: 评估加载不影响任何后续策略采样随机流。
            with torch.random.fork_rng(devices=[]):
                model, _ = load_candidate(path, device)
            directory = output / f'update-{update:04d}'
            rows, summaries = evaluate_conditions(model, baseline, config, seed, directory,
                store, owner, f'{mode}/selection-{update}', progress,
                domain='selection-development', hands=config.selection_hands)
            if reference is None:
                reference = rows
            record = dict(update=update, checkpoint=relative, checkpoint_sha256=digest(path),
                          evaluation=str(directory.relative_to(arm)), summaries=summaries,
                          comparisons=compare_conditions(reference, rows, config))
            evaluated[relative] = record
            atomic_json(directory / 'candidate.json', record)
            del model
        records.append(record)
    rule = selection_rule()
    chosen = choose_candidate(records, rule)
    receipt = dict(schema='model1-selection-v1', rule=rule, nodes=list(config.selection_updates),
                   selection_hands=config.selection_hands, candidates=records,
                   selected_update=chosen['update'], selected_checkpoint=chosen['checkpoint'],
                   selected_sha256=chosen['checkpoint_sha256'], comparison_data_used=False,
                   selection_is_confirmatory=False)
    atomic_json(output / 'report.json', receipt)
    atomic_json(output / 'seal.json', {'report_sha256': digest(output / 'report.json')})
    progress.event('selection_frozen', seed=seed, mode=mode,
                   selected_update=chosen['update'], checkpoint=chosen['checkpoint'])
    return confined(arm, chosen['checkpoint']), receipt


def verify_selection(arm: Path, receipt: dict) -> None:
    """比较开始与结束时重查选择凭证，不能修改选中节点后沿用旧比较结果。"""
    report = arm / 'selection/report.json'
    if (read_json(report) != receipt or digest(report) !=
            read_json(arm / 'selection/seal.json')['report_sha256']):
        raise ValueError('model1.selection_receipt_changed')
    if digest(confined(arm, receipt['selected_checkpoint'])) != receipt['selected_sha256']:
        raise ValueError('model1.selected_checkpoint_changed')
