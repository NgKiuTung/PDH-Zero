"""PDH-Zero v2；运行版本读取已纳入源码校验的 rc5 资源。"""
import json as _json
from pathlib import Path as _Path

__version__ = _json.loads(
    (_Path(__file__).parent / "resources" / "rc5.json").read_text(encoding="utf-8")
)["version"]
