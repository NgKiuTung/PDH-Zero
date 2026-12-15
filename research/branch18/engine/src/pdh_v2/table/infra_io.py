"""PDH 研究代码：操作工具共用的原子文件、哈希和路径边界。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def digest(path: Path) -> str:
    """流式计算文件内容哈希，不读取整个 checkpoint 到内存。"""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    """读取对象；拒绝非有限 JSON 数值。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"rc5.expected_json_object:{path}")
    json.dumps(value, allow_nan=False)
    return value


def atomic_json(path: Path, payload: dict) -> None:
    """临时文件与目标同目录；数据刷盘后原子替换，不跨挂载点重命名。"""
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def confined(root: Path, relative: str, must_exist: bool = True) -> Path:
    """拒绝绝对路径、上行路径及符号链接，不把外部文件纳入快照。"""
    part = Path(relative)
    if part.is_absolute() or ".." in part.parts or not part.parts:
        raise ValueError(f"rc5.unsafe_relative_path:{relative}")
    root = root.resolve()
    path = root / part
    if any(p.is_symlink() for p in (path, *path.parents) if p != root.parent):
        raise ValueError(f"rc5.symlink_not_allowed:{relative}")
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"rc5.path_outside_root:{relative}")
    if must_exist and not path.is_file():
        raise FileNotFoundError(path)
    return path


def verify_manifest(root: Path, name: str = "FILES.sha256") -> dict:
    """校验清单实际内容；拒绝重复、自引用、非法路径和空清单。"""
    root = root.resolve()
    result = {}
    for line in (root / name).read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if match is None:
            raise ValueError(f"rc5.invalid_manifest_line:{name}")
        expected, relative = match.groups()
        relative = Path(relative).as_posix()
        if relative in result or relative == name:
            raise ValueError("rc5.duplicate_or_self_manifest")
        path = confined(root, relative)
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"rc5.manifest_hash_mismatch:{relative}")
        result[relative] = expected
    if not result:
        raise ValueError("rc5.empty_manifest")
    return result


def source_members(root: Path) -> dict:
    """源包仅包含已校验清单，排除运行产物及未登记源码。"""
    members = verify_manifest(root)
    forbidden = {"build", "tmp", ".git", "__pycache__"}
    for rel in members:
        if forbidden.intersection(Path(rel).parts) or Path(rel).suffix in {".pyc", ".so"}:
            raise ValueError(f"rc5.generated_file_in_source_manifest:{rel}")
    actual = set()
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if forbidden.intersection(rel.parts) or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise ValueError(f"rc5.symlink_in_source:{rel}")
        if path.is_file() and rel.as_posix() != "FILES.sha256":
            actual.add(rel.as_posix())
    if actual != set(members):
        raise ValueError("rc5.unmanaged_or_missing_source_file")
    return members
