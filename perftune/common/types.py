"""核心数据类型定义。

五层架构共用：L0 隔离 → L1 执行 → L2 归因 → L3 寻优 → L4 编排
所有层之间只通过这些结构传递数据，不共享内部状态。
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


def _utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


class TargetType(str, Enum):
    """被调优的目标系统类型。"""

    MYSQL = "mysql"
    POSTGRESQL = "postgresql"
    TIDB = "tidb"
    OCEANBASE = "oceanbase"
    CLICKHOUSE = "clickhouse"
    STARROCKS = "starrocks"
    DORIS = "doris"
    SPARK = "spark"
    FLINK = "flink"
    HDFS = "hdfs"
    CEPH = "ceph"
    MINIO = "minio"
    GENERIC = "generic"


class EngineType(str, Enum):
    """L1 执行层支持的压测引擎。"""

    SYSBENCH = "sysbench"
    CLICKBENCH = "clickbench"
    BENCHBASE = "benchbase"
    JMETER = "jmeter"
    K6 = "k6"
    GATLING = "gatling"
    CUSTOM = "custom"


class MetricKind(str, Enum):
    """优化目标的语义类别。"""

    THROUGHPUT = "throughput"
    LATENCY = "latency"
    RESOURCE = "resource"
    MULTI = "multi"


class Direction(int, Enum):
    """指标优化方向。

    -1 表示越小越好（延迟、CPU、内存），+1 表示越大越好（吞吐、QPS）。
    0 表示仅作为观测项，不参与优化。
    """

    MINIMIZE = -1
    IGNORE = 0
    MAXIMIZE = 1


class BottleneckKind(str, Enum):
    """L2 归因层识别出的瓶颈类别。"""

    CPU = "cpu"
    MEMORY = "memory"
    IO = "io"
    LOCK = "lock"
    NETWORK = "network"
    QUERY_PLAN = "query_plan"
    GC = "gc"
    SHUFFLE = "shuffle"
    SKEW = "skew"
    METADATA = "metadata"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Objective:
    """优化目标。

    极致优化几乎总是多目标（受约束最大化），因此支持多指标 + 约束。
    典型：maximize(qps) s.t. p99_latency <= 50ms
    """

    metrics: tuple[str, ...] = ("throughput",)
    directions: tuple[Direction, ...] = (Direction.MAXIMIZE,)
    constraints: dict[str, float] = field(default_factory=dict)
    """约束形如 {"p99_latency_ms": 50.0}，语义为 <= 约束值。"""

    weights: tuple[float, ...] = ()
    """多目标加权求和的权重；为空时用 CEI 采集函数做可行性优先。"""

    def direction_of(self, metric: str) -> Direction:
        if metric in self.metrics:
            idx = self.metrics.index(metric)
            if idx < len(self.directions):
                return self.directions[idx]
        return Direction.IGNORE

    def is_feasible(self, values: dict[str, float]) -> bool:
        """检查是否满足全部约束。不满足约束的结果一律不计入改进。"""
        for name, limit in self.constraints.items():
            actual = values.get(name)
            if actual is None:
                return False
            if actual > limit:
                return False
        return True

    def violated_constraints(self, values: dict[str, float]) -> list[str]:
        out = []
        for name, limit in self.constraints.items():
            actual = values.get(name)
            if actual is None or actual > limit:
                out.append(name)
        return out


@dataclass
class Measurement:
    """一次压测运行的原始结果。

    L1 层产出，L3 层消费。必须携带足够信息以支持统计检验。
    """

    run_id: str
    engine: EngineType
    metrics: dict[str, float] = field(default_factory=dict)
    """指标名 → 数值。约定键名：throughput / qps / p50_latency_ms / p99_latency_ms / cpu_pct ..."""

    samples: dict[str, list[float]] = field(default_factory=dict)
    """指标名 → 多次重复采样值。统计检验基于此字段，不是单点值。"""

    config_snapshot: dict[str, Any] = field(default_factory=dict)
    """本次运行使用的完整配置快照，用于复现与回滚。"""

    duration_sec: float = 0.0
    error_rate: float = 0.0
    timestamp: _dt.datetime = field(default_factory=_utcnow)
    stdout_tail: str = ""
    stderr_tail: str = ""
    returncode: int = 0
    ok: bool = True
    error: str = ""

    def median(self, metric: str) -> float | None:
        vals = self.samples.get(metric)
        if not vals:
            return self.metrics.get(metric)
        ordered = sorted(vals)
        n = len(ordered)
        mid = n // 2
        if n % 2:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / 2.0

    def summary(self) -> dict[str, float]:
        """各指标的中位数摘要，作为比较基准。"""
        out: dict[str, float] = {}
        for name in set(self.metrics) | set(self.samples):
            med = self.median(name)
            if med is not None:
                out[name] = med
        return out


@dataclass
class ComparisonResult:
    """候选配置与基线的比较结论。"""

    better: bool
    """是否构成可接受的改进。噪声带内的"更快"不算改进。"""

    delta: dict[str, float] = field(default_factory=dict)
    """各指标的绝对差值（candidate - baseline）。"""

    improvement_ratio: dict[str, float] = field(default_factory=dict)
    """各指标的相对改进比例，正数表示变好。"""

    within_noise: bool = False
    """是否落在噪声带内——这类结果应当拒绝替换基线。"""

    noise_band: dict[str, float] = field(default_factory=dict)
    """各指标的噪声带宽度（绝对值）。"""

    p_value: float | None = None
    """统计显著性检验的 p 值。"""

    reason: str = ""


@dataclass
class Attribution:
    """L2 归因层输出的瓶颈结论。"""

    kind: BottleneckKind
    confidence: float
    """0–1。低于阈值时上层不应据此做激进变更。"""

    summary: str
    evidence: list[str] = field(default_factory=list)
    """支撑结论的原始证据片段。"""

    suspects: list[str] = field(default_factory=list)
    """可疑对象：表名、SQL 文本、配置项、节点等。"""

    metrics: dict[str, float] = field(default_factory=dict)
    """归因时观测到的量化指标。"""

    layer_hint: str = ""
    """建议的下一步动作方向，例如 "tune_buffer_pool" / "add_index" / "fix_skew"。"""


@dataclass
class Knob:
    """一个可调配置项。"""

    name: str
    value: Any = None
    min_value: Any = None
    max_value: Any = None
    unit: str = ""
    description: str = ""
    dynamic: bool = True
    """是否支持热生效（否则每次调整需要重启，是巨大的时间成本）。"""

    group: str = "general"
    """配置分组，如 memory / io / concurrency / replication。"""

    source: str = "manual"
    """来源：manual / official_docs / llama_manual / forum / lora。"""

    risky: bool = False
    """高风险标记：可能导致数据丢失或持久性下降，必须进黑名单。"""

    def clamp(self, candidate: Any) -> Any:
        """把候选值收敛到合法区间。"""
        if self.min_value is None or self.max_value is None:
            return candidate
        if isinstance(candidate, (int, float)) and isinstance(self.min_value, (int, float)):
            return max(self.min_value, min(self.max_value, candidate))
        return candidate


@dataclass
class Candidate:
    """一次寻优迭代的候选配置与评价。"""

    config: dict[str, Any]
    measurement: Measurement | None = None
    comparison: ComparisonResult | None = None
    accepted: bool = False
    reasoning: str = ""
    """LLM 或搜索算法给出的决策依据，必须可审计。"""


@dataclass
class TunerResult:
    """L3 寻优层的最终产出。"""

    baseline: Measurement | None = None
    best: Measurement | None = None
    best_config: dict[str, Any] = field(default_factory=dict)
    baseline_config: dict[str, Any] = field(default_factory=dict)
    history: list[Candidate] = field(default_factory=list)
    iterations: int = 0
    elapsed_sec: float = 0.0
    converged: bool = False
    stop_reason: str = ""
    report: str = ""
    """人类可读的收益报告：提升多少、多少在噪声内、瓶颈如何转移。"""


@dataclass
class SessionState:
    """一次调优会话的持久化状态，支持断点恢复。"""

    session_id: str
    target: TargetType
    objective: Objective
    status: str = "created"
    """created / isolating / baselining / attributing / optimizing / verifying / done / failed / rolled_back"""

    baseline_config: dict[str, Any] = field(default_factory=dict)
    best_config: dict[str, Any] = field(default_factory=dict)
    current_config: dict[str, Any] = field(default_factory=dict)
    baseline_measurement: Measurement | None = None
    best_measurement: Measurement | None = None
    attributions: list[Attribution] = field(default_factory=list)
    history: list[Candidate] = field(default_factory=list)
    created_at: _dt.datetime = field(default_factory=_utcnow)
    updated_at: _dt.datetime = field(default_factory=_utcnow)
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        obj = cls(
            session_id=data["session_id"],
            target=TargetType(data["target"]),
            objective=Objective(
                metrics=tuple(data["objective"]["metrics"]),
                directions=tuple(Direction(d) for d in data["objective"]["directions"]),
                constraints=data["objective"].get("constraints", {}),
                weights=tuple(data["objective"].get("weights", ())),
            ),
        )
        obj.status = data.get("status", "created")
        obj.baseline_config = data.get("baseline_config", {})
        obj.best_config = data.get("best_config", {})
        obj.current_config = data.get("current_config", {})
        obj.baseline_measurement = (
            Measurement(**data["baseline_measurement"]) if data.get("baseline_measurement") else None
        )
        obj.best_measurement = (
            Measurement(**data["best_measurement"]) if data.get("best_measurement") else None
        )
        obj.attributions = [Attribution(**a) for a in data.get("attributions", [])]
        obj.created_at = _dt.datetime.fromisoformat(data["created_at"])
        obj.updated_at = _dt.datetime.fromisoformat(data["updated_at"])
        obj.notes = data.get("notes", [])
        obj.metadata = data.get("metadata", {})
        return obj
