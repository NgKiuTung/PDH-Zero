"""PDH 研究代码：只读预检输入、源码、资源与历史登记，不隐式启动实验。"""
from __future__ import annotations

from pathlib import Path
import shutil
import sqlite3

from pdh_v2.table.infra_io import digest, read_json, source_members
from pdh_v2.table.ops_state import active_registry_users


def checked_request(source: Path, project: Path, baseline: Path, dataset: Path,
                    registry: Path, config: Path, run: Path, max_seconds: int) -> dict:
    """显式输入绑定到新 evidence 目录；不会搜索 latest 或创建空登记库。"""
    project, source, run = project.resolve(), source.resolve(), run.resolve()
    if not project.is_dir() or not (project / "evidence").is_dir():
        raise ValueError("rc5.project_layout_missing")
    if not run.is_relative_to(project / "evidence") or run == project / "evidence":
        raise ValueError("rc5.output_not_in_project_evidence")
    if run.is_relative_to(source) or source.is_relative_to(run):
        raise ValueError("rc5.source_evidence_overlap")
    if type(max_seconds) is not int or not 1 <= max_seconds <= 86400:
        raise ValueError("rc5.invalid_outer_budget")
    inputs = dict(baseline=baseline, dataset=dataset, registry=registry, config=config)
    for name, path in inputs.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"rc5.input_missing_or_symlink:{name}")
        if path.resolve().is_relative_to(run):
            raise ValueError(f"rc5.input_inside_output:{name}")
    if not registry.resolve().is_relative_to(project / "evidence"):
        raise ValueError("rc5.registry_outside_evidence")
    return dict(source=str(source), project=str(project), run=str(run),
                max_seconds=max_seconds, **{k: str(v.resolve()) for k, v in inputs.items()})


def _registry_check(path: Path, required: set) -> None:
    # Read-only access is deliberate: ExposureStore would create tables in an empty DB.
    with path.open("rb") as stream:
        if stream.read(16) != b"SQLite format 3\x00":
            raise ValueError("rc5.invalid_registry_header")
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5) as connection:
        if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("rc5.registry_quick_check_failed")
        known = set(connection.execute("SELECT digest,role FROM rc5_sources"))
        if not required <= known:
            raise ValueError("rc5.known_historical_exposure_not_imported")


def preflight(request: dict) -> dict:
    """实际加载 CPU 输入并验证 native ABI；返回只读证据，不生成新墙。"""
    import torch
    from pdh_v2.native import configure
    from pdh_v2.runtime import detect_resources
    from pdh_v2.table.data import contract, load_baseline
    from pdh_v2.table.dataset import load_dataset
    from pdh_v2.table.process_control import validate_device
    from pdh_v2.table.study_contract import read_config
    paths = {k: Path(request[k]) for k in ("source", "project", "baseline",
                                         "dataset", "registry", "config")}
    members = source_members(paths["source"])
    config = read_config(paths["config"])
    users = active_registry_users(paths["registry"])
    if users:
        raise RuntimeError(f"rc5.registry_busy:{users}")
    resource = detect_resources()
    if config.workers > max(1, int(resource["effective_cpu_equivalents"])):
        raise ValueError("rc5.workers_exceed_resource_budget")
    free = shutil.disk_usage(paths["project"]).free
    if free < 8 * 1024**3:
        raise RuntimeError("rc5.disk_below_8GiB")
    expected = contract()
    required = {(sha, role) for role, values in expected["historical_replay_sha256"].items()
                for sha in values}
    _registry_check(paths["registry"], required)
    model = load_baseline(paths["baseline"], torch.device("cpu"))
    data = load_dataset(paths["dataset"])
    configure(config.backend)
    validate_device(config.device)
    hashes = {k: digest(paths[k]) for k in ("baseline", "dataset", "config", "registry")}
    hashes["source_manifest"] = digest(paths["source"] / "FILES.sha256")
    hashes["dataset_receipt"] = digest(paths["dataset"].with_suffix(".json"))
    del model, data
    return dict(status="PASS", hashes=hashes, source_files=len(members), resources=resource,
                disk_free_bytes=free, config=config.to_dict(), gpu_training_started=False,
                historical_wall_coverage="partial", baseline_label="d000000266137")


def verify_inputs(request: dict, receipt: dict) -> None:
    """后台实际启动前重查内容，阻断预检到执行之间的输入漂移。"""
    for name in ("baseline", "dataset", "config", "registry"):
        if digest(Path(request[name])) != receipt["hashes"][name]:
            raise ValueError(f"rc5.input_changed_after_preflight:{name}")
    dataset = Path(request["dataset"])
    if digest(dataset.with_suffix(".json")) != receipt["hashes"]["dataset_receipt"]:
        raise ValueError("rc5.dataset_receipt_changed_after_preflight")
    copied_config = Path(request["run"]) / "config.json"
    if digest(copied_config) != receipt["hashes"]["config"]:
        raise ValueError("rc5.frozen_config_copy_changed")
    source = Path(request["source"])
    source_members(source)
    if digest(source / "FILES.sha256") != receipt["hashes"]["source_manifest"]:
        raise ValueError("rc5.source_changed_after_preflight")
