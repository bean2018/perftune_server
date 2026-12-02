"""统一异常体系。"""

from __future__ import annotations


class PerfTuneError(Exception):
    """所有异常的基类。"""

    def __init__(self, message: str, *, detail: str = ""):
        super().__init__(message)
        self.message = message
        self.detail = detail

    def __str__(self) -> str:
        if self.detail:
            return f"{self.message}\n  detail: {self.detail}"
        return self.message


class ConfigError(PerfTuneError):
    """配置缺失或非法。"""


class IsolationError(PerfTuneError):
    """L0 隔离层操作失败。"""


class RollbackError(IsolationError):
    """回滚失败——这是最严重的错误，必须立刻人工介入。"""


class ExecutionError(PerfTuneError):
    """L1 执行层压测失败。"""


class MeasurementError(ExecutionError):
    """测量结果不可用。"""


class AttributionError(PerfTuneError):
    """L2 归因失败。"""


class OptimizationError(PerfTuneError):
    """L3 寻优失败。"""


class ConstraintViolation(OptimizationError):
    """候选配置违反硬约束。"""


class CorrectnessGateError(OptimizationError):
    """正确性门禁未通过——候选配置行为与基线不一致。"""


class OrchestrationError(PerfTuneError):
    """L4 编排失败。"""


class HumanApprovalRequired(OrchestrationError):
    """需要人工审批才能继续。"""

    def __init__(self, message: str, *, pending_action: dict | None = None):
        super().__init__(message)
        self.pending_action = pending_action or {}


class TargetUnavailable(PerfTuneError):
    """目标系统不可达。"""
