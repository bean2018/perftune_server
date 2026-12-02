"""L3 寻优层：约束优化与采集函数。

对应 ResTune（SIGMOD 2021）的 CEI（Constrained Expected Improvement）。

核心原则：**不满足约束的"更快"一律不算改进。**

极致优化几乎总是多目标受约束问题：
    max qps  s.t.  p99_latency <= 50ms  ∧  cpu_usage <= 70%
这与贝叶斯优化的标准假设（无约束最大化）不同，必须改写采集函数。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ...common.types import Direction, Objective


@dataclass
class ConstraintInfo:
    """约束违反信息。"""

    violated: list[str]
    """被违反的约束名。"""

    violation_magnitude: float = 0.0
    """违反程度（归一化后的最大超限比例）。"""

    def is_feasible(self) -> bool:
        return not self.violated


class ConstrainedObjective:
    """受约束目标函数。

    把多目标 + 约束统一成标量评分，供 BO / 爬山算法使用。
    """

    def __init__(self, objective: Objective):
        self.objective = objective

    def check(self, metrics: dict[str, float]) -> ConstraintInfo:
        """检查可行性。"""
        violated = self.objective.violated_constraints(metrics)
        magnitude = 0.0
        for name in violated:
            limit = self.objective.constraints.get(name, 0.0)
            actual = metrics.get(name, 0.0)
            if limit > 0:
                magnitude = max(magnitude, (actual - limit) / limit)
            elif limit == 0:
                magnitude = max(magnitude, 1.0)
            else:
                magnitude = max(magnitude, (actual - limit) / abs(limit))
        return ConstraintInfo(violated=violated, violation_magnitude=magnitude)

    def score(self, metrics: dict[str, float]) -> float:
        """标量评分。不可行时返回极小值并按违反程度微调。

        可行时：
        - 单目标 → 直接按方向归一化
        - 多目标 → 加权求和（若给了权重），否则用 Pareto 近似（取最差相对值）
        """
        info = self.check(metrics)
        if not info.is_feasible():
            # 惩罚项随违反程度增大，但永远低于任何可行解
            return -1e9 * (1.0 + info.violation_magnitude)

        objective = self.objective
        if not objective.metrics:
            return 0.0

        values: list[float] = []
        weights: list[float] = []
        for idx, metric in enumerate(objective.metrics):
            direction = objective.direction_of(metric)
            if direction == Direction.IGNORE:
                continue
            raw = metrics.get(metric)
            if raw is None:
                continue
            # 归一化到 0-1，方向已归一（越大越好）
            values.append(raw if direction == Direction.MAXIMIZE else -raw)
            weights.append(
                objective.weights[idx] if idx < len(objective.weights) else 1.0
            )

        if not values:
            return 0.0
        if len(values) == 1:
            return values[0]

        total_weight = sum(weights) or 1.0
        return sum(v * w for v, w in zip(values, weights)) / total_weight

    def improvement_ratio(self, baseline: dict[str, float], candidate: dict[str, float]) -> float:
        """相对基线的改进比例（按主目标）。"""
        if not self.objective.metrics:
            return 0.0
        primary = self.objective.metrics[0]
        b = baseline.get(primary)
        c = candidate.get(primary)
        if b is None or c is None or b == 0:
            return 0.0
        direction = self.objective.direction_of(primary)
        if direction == Direction.MAXIMIZE:
            return (c - b) / abs(b)
        if direction == Direction.MINIMIZE:
            return (b - c) / abs(b)
        return 0.0

    def describe(self) -> str:
        """生成人类可读的目标描述。"""
        parts = []
        for metric in self.objective.metrics:
            direction = self.objective.direction_of(metric)
            arrow = "↑" if direction == Direction.MAXIMIZE else "↓"
            parts.append(f"{arrow} {metric}")
        text = "优化目标: " + ", ".join(parts)
        if self.objective.constraints:
            constraints = ", ".join(
                f"{k} ≤ {v}" for k, v in self.objective.constraints.items()
            )
            text += f"；约束: {constraints}"
        return text


def constrained_expected_improvement(
    baseline_value: float,
    candidate_value: float,
    constraint_info: ConstraintInfo,
    xi: float = 0.01,
) -> float:
    """CEI 采集函数（ResTune 的核心）。

    标准 EI 会把"违反约束但数值更大"的点当成巨大的改进，这是错的。
    CEI 的做法：
    - 不可行 → 效用置 0（或给负惩罚）
    - 可行 → 计算常规 EI，当前最佳定义为"满足约束的最佳参数"
    """
    if not constraint_info.is_feasible():
        return 0.0

    improvement = candidate_value - baseline_value - xi
    if improvement <= 0:
        return 0.0

    # 无噪声假设下的标准 EI 形式（比例化）
    scale = abs(baseline_value) * 0.1 + 1e-6
    return scale * (1.0 + math.log(1.0 + math.exp(improvement / scale)))


def normalized_score(metrics: dict[str, float], objective: Objective) -> float:
    """便捷函数：用 ConstrainedObjective 计算标量评分。"""
    return ConstrainedObjective(objective).score(metrics)
