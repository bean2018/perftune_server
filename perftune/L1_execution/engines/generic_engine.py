"""通用命令引擎。

适用场景：
- 自研系统的压测脚本
- k6 / JMeter / Gatling 的命令行封装
- 任何"跑一个命令、grep 出指标"的场景

通过正则模板把输出映射到指标名，无需为每个工具写一个类。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ...common.types import EngineType
from .base import LoadEngine, LoadTestSpec


@dataclass
class MetricPattern:
    """指标提取规则。"""

    metric: str
    pattern: str
    """正则，需含一个数字捕获组。"""

    group: int = 1
    scale: float = 1.0
    """数值缩放，例如把 ms 转成 s 就填 0.001。"""

    required: bool = True
    """required=True 时匹配不到会导致整个解析失败——用于正确性门禁。"""


@dataclass
class GenericEngineConfig:
    """通用引擎配置。"""

    binary: str = ""
    base_args: list[str] = field(default_factory=list)
    metric_patterns: list[MetricPattern] = field(default_factory=list)
    timeout: int = 3600
    """timeout 单独放这里，便于用 dataclasses.replace 定制。"""


class GenericEngine(LoadEngine):
    engine_type = EngineType.CUSTOM
    name = "generic"

    def __init__(self, config: GenericEngineConfig | None = None, **kwargs):
        super().__init__(binary=(config.binary if config else None), timeout=(config.timeout if config else 3600))
        self.config = config or GenericEngineConfig()

    def build_command(self, spec: LoadTestSpec) -> list[str]:
        args = [self.binary or self.config.binary]
        args.extend(self.config.base_args)
        args.extend(spec.extra_args)
        return args

    def parse_output(self, stdout: str, stderr: str, spec: LoadTestSpec) -> dict[str, float]:
        metrics: dict[str, float] = {}
        missing: list[str] = []
        combined = stdout + "\n" + stderr

        for mp in self.config.metric_patterns:
            match = re.search(mp.pattern, combined, re.IGNORECASE | re.MULTILINE)
            if not match:
                if mp.required:
                    missing.append(mp.metric)
                continue
            try:
                value = float(match.group(mp.group).replace(",", "").replace("%", ""))
            except (ValueError, IndexError):
                if mp.required:
                    missing.append(mp.metric)
                continue
            metrics[mp.metric] = value * mp.scale

        if missing:
            raise ValueError(f"未能解析必需的指标: {', '.join(missing)}")

        return metrics
