"""PDH 研究代码：两种对照的列语义明确，不能把冻结基线差值误当增量。"""
from __future__ import annotations

import csv
from pathlib import Path

FIELDS = (
    "seed", "arm", "opponent", "checkpoint_sha256",
    "delta_vs_frozen", "frozen_ci_low", "frozen_ci_high", "frozen_gate",
    "delta_vs_same_budget", "same_budget_ci_low", "same_budget_ci_high",
    "same_budget_gate", "decision", "hands", "decisions",
    "delta_vs_prior_joint", "prior_ci_low", "prior_ci_high", "prior_gate",
)


def initialize_results(output: Path) -> None:
    """新文件写入表头；已有结果不得覆盖。"""
    with (output / "results.tsv").open("x", newline="", encoding="utf-8") as stream:
        csv.writer(stream, delimiter="\t").writerow(FIELDS)


def write_trial(output: Path, record: dict, events) -> None:
    """所有列直接来源于同一 trial，保留两套真实门禁与最终决定。"""
    events.write(record)
    with (output / "results.tsv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        for opponent, frozen in record["comparisons"].items():
            same = record["versus_same_budget_original"][opponent]
            a, b = frozen["comparison"]["score"], same["comparison"]["score"]
            prior = record.get('versus_same_architecture_prior')
            extra = ('', '', '', '')
            if prior is not None:
                c = prior[opponent]['comparison']['score']
                extra = (c['delta'], *c['ci95'], prior[opponent]['gate'])
            writer.writerow((record["seed"], record["mode"], opponent,
                record["checkpoint_sha256"], a["delta"], *a["ci95"], frozen["gate"],
                b["delta"], *b["ci95"], same["gate"], record["decision"]["status"],
                record["training"]["complete_hands"],
                record["training"]["learner_decisions"], *extra))


def write_reference(output: Path, seed: int, opponents, checkpoint_sha: str) -> None:
    """未训练参考没有同预算增量，留空而不是伪造零差区间。"""
    with (output / "results.tsv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        for opponent in opponents:
            writer.writerow((seed, "frozen_reference", opponent, checkpoint_sha,
                             0, 0, 0, "REFERENCE", "", "", "", "", "reference", 0, 0,
                             '', '', '', ''))
