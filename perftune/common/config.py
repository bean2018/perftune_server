"""配置管理：YAML 分层加载 + 环境变量覆盖。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    """分���化配置。

    加载顺序（后者覆盖前者）：
      1. 内置默认值
      2. configs/default.yaml
      3. 用户配置 ~/.perftune/config.yaml
      4. 项目内 perftune.local.yaml
      5. 环境变量 PERFTUNE__<SECTION>__<KEY>
    """

    def __init__(self, data: dict[str, Any], path: Path | None = None):
        self._data = data
        self.path = path

    @property
    def data(self) -> dict[str, Any]:
        return self._data

    def get(self, dotted: str, default: Any = None) -> Any:
        """按点号路径读取，如 config.get("L1.measurement.repeats")。"""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        value = self._data.get(name)
        return value if isinstance(value, dict) else {}

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        root = Path(__file__).resolve().parents[2]
        data: dict[str, Any] = {}

        default_file = root / "configs" / "default.yaml"
        if default_file.exists():
            data = _deep_merge(data, _read_yaml(default_file))

        candidates = [
            Path.home() / ".perftune" / "config.yaml",
            root / "perftune.local.yaml",
        ]
        if path:
            candidates.insert(0, Path(path))
        for candidate in candidates:
            if candidate.exists():
                data = _deep_merge(data, _read_yaml(candidate))

        data = _apply_env_overrides(data)
        return cls(data, Path(path) if path else None)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    return loaded if isinstance(loaded, dict) else {}


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """环境变量覆盖：PERFTUNE__L3__SEARCH__ITERATIONS=50 → data["L3"]["search"]["iterations"]"""
    for env_key, env_value in os.environ.items():
        if not env_key.startswith("PERFTUNE__"):
            continue
        parts = [p.lower() for p in env_key[len("PERFTUNE__"):].split("__") if p]
        if not parts:
            continue
        node = data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                break
        else:
            node[parts[-1]] = _coerce(env_value)
    return data


def _coerce(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none", ""}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value
