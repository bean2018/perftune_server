"""L4 编排层：专家 Copilot。

复刻 PerfPilot-Hub 的 Pilot + Copilot 模式：
- Pilot 负责编排与委派
- Copilot 各自负责性能测试生命周期的一个阶段

每个 Copilot 的契约：
- name: 标识
- stage: 所处阶段
- capabilities: 能做什么
- execute(): 执行并返回结构化结果
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ...common.types import Attribution, Measurement, Objective, TargetType


@dataclass
class CopilotContext:
    """Copilot 共享上下文。"""

    session_id: str
    target: TargetType
    objective: Objective
    target_desc: str = ""
    workload_desc: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    """目标系统的连接/运行配置。"""

    artifacts: dict[str, Any] = field(default_factory=dict)
    """各阶段产出的中间结果，如 baseline_measurement / attributions。"""

    notes: list[str] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return self.artifacts.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.artifacts[key] = value


@dataclass
class CopilotResult:
    """Copilot 执行结果。"""

    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    next_action: str = ""
    """建议的下一步动作标识。"""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "summary": self.summary,
            "data": self.data,
            "errors": self.errors,
            "warnings": self.warnings,
            "next_action": self.next_action,
        }


class Copilot(ABC):
    """Copilot 基类。"""

    name: str = "copilot"
    stage: str = "generic"
    capabilities: tuple[str, ...] = ()

    @abstractmethod
    def execute(self, context: CopilotContext) -> CopilotResult:
        """执行本阶段的职责。"""

    def can_handle(self, intent: str) -> bool:
        """判断是否能处理某个意图。"""
        return intent in self.capabilities or intent == self.stage

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stage": self.stage,
            "capabilities": list(self.capabilities),
        }
