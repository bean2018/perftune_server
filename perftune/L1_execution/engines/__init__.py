"""压测引擎注册表。"""

from __future__ import annotations

from ...common.exceptions import ExecutionError
from ...common.types import EngineType
from .base import LoadEngine, LoadTestSpec
from .clickbench_engine import ClickBenchEngine
from .generic_engine import GenericEngine, GenericEngineConfig, MetricPattern
from .sysbench_engine import SysbenchEngine

_ENGINES: dict[EngineType, type[LoadEngine]] = {
    EngineType.SYSBENCH: SysbenchEngine,
    EngineType.CLICKBENCH: ClickBenchEngine,
    EngineType.CUSTOM: GenericEngine,
}


def get_engine(engine: EngineType, **kwargs) -> LoadEngine:
    """按类型获取引擎实例。"""
    cls = _ENGINES.get(engine)
    if cls is None:
        raise ExecutionError(
            f"未注册的压测引擎: {engine}",
            detail=f"可用: {', '.join(e.value for e in _ENGINES)}",
        )
    if cls is GenericEngine:
        return GenericEngine(**kwargs)
    return cls(**kwargs)


def available_engines() -> dict[str, bool]:
    """探测本机可用的压测引擎。"""
    out: dict[str, bool] = {}
    for engine in (EngineType.SYSBENCH, EngineType.CLICKBENCH):
        try:
            out[engine.value] = _ENGINES[engine]().is_available()
        except Exception:
            out[engine.value] = False
    return out


__all__ = [
    "LoadEngine",
    "LoadTestSpec",
    "SysbenchEngine",
    "ClickBenchEngine",
    "GenericEngine",
    "GenericEngineConfig",
    "MetricPattern",
    "get_engine",
    "available_engines",
]
