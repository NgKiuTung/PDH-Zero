"""PDH 研究代码：Linux 进程身份与只读状态，防止陈旧 PID 被当成当前任务。"""
from __future__ import annotations

import os
from pathlib import Path

from pdh_v2.table.infra_io import read_json


def process_identity(pid: int) -> dict | None:
    """启动 tick 与系统启动标识共同定位进程；退出和僵尸返回空。"""
    if type(pid) is not int or pid < 1:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        if fields[0] in {"Z", "X"}:
            return None
        return dict(pid=pid, start_ticks=fields[19], pgid=int(fields[2]),
                    boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    except (OSError, IndexError, ValueError):
        return None


def is_alive(identity: dict | None) -> bool:
    """只接受完整身份；旧版只有 PID 的记录不推测为存活。"""
    if not identity or not {"pid", "start_ticks", "pgid", "boot_id"} <= identity.keys():
        return False
    current = process_identity(identity["pid"])
    return current is not None and all(current[k] == identity[k] for k in current)


def active_registry_users(registry: Path) -> list[int]:
    """查找使用同一登记库的现有 rc5 study，不打印命令中的其他参数。"""
    users = []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit() or int(directory.name) == os.getpid():
            continue
        try:
            args = (directory / "cmdline").read_bytes().decode().split("\0")
            if not any(a.endswith("/rc5.py") or a == "tools/rc5.py" for a in args):
                continue
            if "study" not in args or "--registry" not in args:
                continue
            candidate = Path(args[args.index("--registry") + 1])
            if not candidate.is_absolute():
                candidate = (directory / "cwd").resolve() / candidate
            if candidate.resolve() == registry.resolve():
                users.append(int(directory.name))
        except (OSError, ValueError, IndexError):
            continue
    return users


def _read_optional(path: Path) -> dict | None:
    return read_json(path) if path.is_file() else None


def _last_update(run: Path, progress: dict | None) -> dict | None:
    mode = str((progress or {}).get("mode", "")).split("/", 1)[0]
    if not progress or mode not in {
            "baseline", "diagnostic", "prior_joint", "joint"}:
        return None
    seed = progress.get("seed")
    if type(seed) is not int:
        return None
    path = run / "study" / f"seed-{seed}" / mode / "updates.jsonl"
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        lines = stream.read().split(b"\n")
    import json
    for line in reversed(lines[:-1]):
        try:
            return json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
    return None


def status(run: Path) -> dict:
    """最终状态以 supervisor 退出凭证为准，训练报告不意味着评估完成。"""
    request = read_json(run / "job.json")
    receipt = _read_optional(run / "supervisor.json")
    child = _read_optional(run / "child.json")
    exit_record = _read_optional(run / "exit.json")
    progress = _read_optional(run / "study/status.json")
    result = dict(run=str(run.resolve()), job_id=request["job_id"],
                  progress=progress, supervisor_alive=is_alive(receipt),
                  child_alive=is_alive(child), exit=exit_record,
                  last_committed_update=_last_update(run, progress))
    if exit_record is not None:
        result["state"] = exit_record["state"]
    elif result["supervisor_alive"]:
        result["state"] = "running" if result["child_alive"] else "starting"
    else:
        result["state"] = "unconfirmed_exit"
    if (result["state"] == "completed"
            and (result["supervisor_alive"] or result["child_alive"])):
        result["state"] = "finishing"
    return result
