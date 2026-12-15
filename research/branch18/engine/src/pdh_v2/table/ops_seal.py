"""PDH 研究代码：终止任务的不可变归档；不向源实验追加分析或清单。"""
from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile
import zipfile

from pdh_v2.table.infra_io import digest, read_json, source_members
from pdh_v2.table.ops_state import status


def package_source(source: Path, output: Path) -> dict:
    """从已校验清单生成干净源 ZIP；不会把自己的临时文件扫入清单。"""
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source) or output.exists() or output.suffix != ".zip":
        raise ValueError("rc5.invalid_source_package_output")
    files = source_members(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in (*files, "FILES.sha256"):
            archive.write(source / relative, Path(source.name) / relative)
    checksum = digest(output)
    with output.with_name(output.name + ".sha256").open(
            "x", encoding="utf-8", newline="\n") as stream:
        stream.write(f"{checksum}  {output.name}\n")
    return dict(status="PASS", files=len(files), sha256=checksum, output=str(output))


def _completed(run: Path) -> None:
    if (run / "job.json").is_file():
        current = status(run)
        if (current["state"] not in {"completed", "crash", "stopped", "timed_out"}
                or current["supervisor_alive"] or current["child_alive"]):
            raise ValueError("rc5.cannot_seal_active_or_unconfirmed_run")
    else:
        if not (run / "launcher.exitcode").is_file():
            raise ValueError("rc5.legacy_run_exit_not_recorded")
        int((run / "launcher.exitcode").read_text())
        if not any((run / "study" / name).is_file() for name in ("report.json", "failure.json")):
            raise ValueError("rc5.legacy_run_result_missing")


def seal_run(run: Path, output: Path) -> dict:
    """保存全体原始文件及归档专用清单；失败 run 同样可封存。"""
    run, output = run.resolve(), output.resolve()
    if output.is_relative_to(run) or output.exists() or not output.name.endswith(".tar.gz"):
        raise ValueError("rc5.invalid_seal_output")
    _completed(run)
    members = {}
    for path in sorted(run.rglob("*")):
        if path.is_symlink():
            raise ValueError("rc5.symlink_in_evidence")
        if path.is_file():
            members[path.relative_to(run).as_posix()] = digest(path)
        elif not path.is_dir():
            raise ValueError("rc5.special_file_in_evidence")
    if not members or any(p.endswith(("-wal", "-shm")) for p in members):
        raise ValueError("rc5.unstable_evidence_or_empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as raw:
        with tarfile.open(fileobj=raw, mode="w:gz") as archive:
            for relative in members:
                archive.add(run / relative, arcname="evidence/" + relative, recursive=False)
            raw_index = json.dumps(members, indent=2).encode()
            info = tarfile.TarInfo("ARCHIVE_CONTENT_SHA256.json")
            info.size = len(raw_index)
            archive.addfile(info, io.BytesIO(raw_index))
    after = {p.relative_to(run).as_posix(): digest(p) for p in run.rglob("*") if p.is_file()}
    if members != after:
        raise ValueError("rc5.evidence_changed_during_seal")
    checksum = digest(output)
    with output.with_name(output.name + ".sha256").open(
            "x", encoding="utf-8", newline="\n") as stream:
        stream.write(f"{checksum}  {output.name}\n")
    return dict(status="PASS", files=len(members), output=str(output), sha256=checksum,
                source_unmodified=True, experiment_pass_not_implied=True)
