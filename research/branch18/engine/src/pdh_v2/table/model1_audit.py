"""PDH 研究代码：从 Selection-Dev 原始记录复算冻结选择，不挑新模型。"""
from __future__ import annotations

from pathlib import Path

from pdh_v2.table.infra_io import confined, digest, read_json
from pdh_v2.table.model1_selection import (
    candidate_nodes, choose_candidate, selection_rule, verify_selection,
)
from pdh_v2.table.study_evaluation import compare_conditions
from pdh_v2.table.trajectory_checks import evaluation_index, json_rows


def audit_selection(arm: Path, training: dict, receipt: dict, config, equivalent) -> None:
    """同一次受保护选择规则与原始配对记录需同时一致；完整文件哈希由外层检验。"""
    verify_selection(arm, receipt)
    if (receipt['rule'] != selection_rule()
            or tuple(receipt['nodes']) != tuple(config.selection_updates)):
        raise ValueError('model1.selection_rule_changed')
    records, reference = receipt['candidates'], None
    nodes = candidate_nodes(training, tuple(config.selection_updates))
    if len(records) != len(nodes):
        raise ValueError('model1.selection_count_mismatch')
    for record, (update, relative) in zip(records, nodes):
        if record['update'] != update or record['checkpoint'] != relative:
            raise ValueError('model1.selection_effective_path_mismatch')
        if digest(confined(arm, relative)) != record['checkpoint_sha256']:
            raise ValueError('model1.selection_candidate_hash_mismatch')
        rows = {}
        for opponent in config.opponents:
            # confined 校验到文件，不能允许候选指针逃出归档。
            path = confined(arm, record['evaluation'] + '/' + opponent + '/results.jsonl')
            evaluation_index(path.parent, config.selection_hands)
            rows[opponent] = list(json_rows(path))
        if reference is None:
            reference = rows
        if not equivalent(record['comparisons'], compare_conditions(reference, rows, config)):
            raise ValueError('model1.selection_comparison_mismatch')
    chosen = choose_candidate(records, receipt['rule'])
    if (receipt['selected_update'], receipt['selected_checkpoint']) != (
            chosen['update'], chosen['checkpoint']):
        raise ValueError('model1.saved_selection_not_reproducible')


def audit_mirror_selection(arm: Path, receipt: dict, baseline_receipt: dict) -> None:
    """诊断继承同一个预注册节点，不能在复审时独立选择更好的一次镜像。"""
    verify_selection(arm, receipt)
    if (receipt['selected_update'] != baseline_receipt['selected_update'] or
            receipt['source_baseline_selected_sha256'] != baseline_receipt['selected_sha256']):
        raise ValueError('model1.diagnostic_selection_not_mirrored')