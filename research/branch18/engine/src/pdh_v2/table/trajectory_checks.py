"""PDH 研究代码：按完整动作与结算比较轨迹，不用终局摘要代替过程。"""
from __future__ import annotations

import gzip
import hashlib
import json
from itertools import zip_longest
from pathlib import Path


def json_rows(path: Path):
    """流式读取完整 JSON 行；截断、非对象或非有限数值一律拒绝。"""
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"rc5.empty_json_row:{path}:{number}")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"rc5.invalid_json_row:{path}:{number}")
            json.dumps(row, allow_nan=False)
            yield row


def _record_key(row: dict) -> tuple:
    transcript, audit = row["transcript"], row["audit"]
    needed = {"session_seed", "initial_revealed_retained", "before_dealer",
              "settlement_events", "outcome"}
    if not needed <= audit.keys() or not isinstance(audit["settlement_events"], list):
        raise ValueError("rc5.missing_settlement_audit")
    if not {"rule_source_sha256", "state_sha256", "dealer", "hand_id"} <= transcript.keys():
        raise ValueError("rc5.incomplete_transcript")
    if not isinstance(transcript["actions"], list) or not transcript["actions"]:
        raise ValueError("rc5.missing_actions")
    if len(transcript["wall"]) != 136 or set(transcript["wall"]) != set(range(136)):
        raise ValueError("rc5.invalid_wall")
    receipt = row["receipt"]
    if len(receipt) != 4 or any(type(v) is not int for v in receipt) or sum(receipt):
        raise ValueError("rc5.invalid_receipt")
    for name, value in (("seed", audit["session_seed"]), ("env", row["env_index"]),
                        ("update", row["update"])):
        if type(value) is not int or value < 0:
            raise ValueError(f"rc5.invalid_trajectory_{name}")
    if not isinstance(transcript["hand_id"], str):
        raise ValueError("rc5.invalid_hand_id")
    return row["update"], audit["session_seed"], transcript["hand_id"], row["env_index"]


def _digest(row: dict) -> str:
    raw = json.dumps(row, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def training_index(path: Path, expected_hands: int | None = None) -> dict:
    """包含完整原始记录的规范摘要；只保留小索引，不全量解压到内存。"""
    result = {}
    for row in json_rows(path):
        key = _record_key(row)
        if key in result:
            raise ValueError("rc5.duplicate_training_hand")
        result[key] = _digest(row)
    if not result or (expected_hands is not None and len(result) != expected_hands):
        raise ValueError("rc5.training_hand_count_mismatch")
    return result


def evaluation_index(directory: Path, expected_hands: int | None = None) -> dict:
    """逐行绑定结果和完整牌谱；比较按墙/座位索引，与文件完成顺序无关。"""
    result, groups = {}, {}
    pairs = zip_longest(json_rows(directory / "hands.jsonl.gz"),
                        json_rows(directory / "results.jsonl"))
    for record, row in pairs:
        if record is None or row is None:
            raise ValueError("rc5.replay_result_length_mismatch")
        _record_key(record)
        seed, seat = row["wall_seed"], row["candidate_seat"]
        if type(seed) is not int or type(seat) is not int or seat not in range(4):
            raise ValueError("rc5.invalid_evaluation_key")
        key = seed, seat
        if key in result:
            raise ValueError("rc5.duplicate_evaluation_key")
        if (seed != record["audit"]["session_seed"]
                or row["env_index"] != record["env_index"]
                or row["state_sha256"] != record["transcript"]["state_sha256"]
                or row["action_events"] != len(record["transcript"]["actions"])
                or row["score"] != record["receipt"][seat]):
            raise ValueError("rc5.result_replay_binding_mismatch")
        if (row["win"] != int(seat in record["winners"])
                or row["draw"] != int(record["draw"])
                or row["point_shoot"] != int(record["discarder"] == seat)):
            raise ValueError("rc5.result_outcome_mismatch")
        result[key] = _digest(record)
        groups.setdefault(seed, set()).add(seat)
    if (not result or any(seats != set(range(4)) for seats in groups.values())
            or (expected_hands is not None and len(result) != expected_hands)):
        raise ValueError("rc5.incomplete_evaluation_walls")
    return result


def compare_training(left: Path, right: Path, hands: int) -> bool:
    """完整训练手的行动、审计和结算必须一致；不比较 gzip 元数据。"""
    return training_index(left, hands) == training_index(right, hands)


def compare_evaluation(left: Path, right: Path, hands: int) -> bool:
    """等预算评估的每个墙/座位完整记录必须一致。"""
    return evaluation_index(left, hands) == evaluation_index(right, hands)
