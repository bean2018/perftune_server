"""L3 寻优层：搜索算法。

提供三种搜索策略，对应不同场景：

- BayesianOptimizer : 贝叶斯优化（GPTuner 路线）。适合评估预算有限、需要
  建模旋钮间相互作用的场景。
- HillClimber : 爬山法（inference-optimisation-skill 路线）。适合"单变量迭代"
  且旋钮之间耦合弱的情况，实现简单、每次迭代可归因。
- GreedyLlm : LLM 直接提议 + 验证。适合 LLM 有强领域知识时的冷启动。

三者共用同一套"评估回调"接口，可以自由混用。
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ...common.exceptions import OptimizationError
from ...common.types import Candidate, Direction, Knob, Measurement, Objective
from ..space.knob_space import KnobSpace
from .constrained import ConstrainedObjective, constrained_expected_improvement


@dataclass
class SearchConfig:
    """搜索配置。"""

    max_iterations: int = 50
    """最大迭代次数。"""

    max_evaluations: int = 200
    """最大评估次数（一次迭代可能评估多个候选）。"""

    budget_sec: float = 3600.0
    """时间预算。"""

    exploration_ratio: float = 0.3
    """探索/利用比例。探索比例过高会浪费预算在明显无用的区域。"""

    initial_samples: int = 8
    """初始采样点数（BO 需要）。"""

    seed: int | None = None
    noise_tolerance: float = 0.0
    """连续多少轮无改进就停止。"""


@dataclass
class SearchState:
    """搜索状态。"""

    best_score: float = float("-inf")
    best_config: dict[str, Any] = field(default_factory=dict)
    best_measurement: Measurement | None = None
    history: list[Candidate] = field(default_factory=list)
    evaluations: int = 0
    iterations: int = 0
    start_time: float = field(default_factory=time.time)


# 评估回调：给定配置，返回测量结果
Evaluator = Callable[[dict[str, Any]], Measurement]


class BaseSearcher:
    """搜索器基类。"""

    def __init__(self, objective: Objective, config: SearchConfig | None = None):
        self.objective = objective
        self.config = config or SearchConfig()
        self.scored = ConstrainedObjective(objective)
        self.state = SearchState()
        self._rng = random.Random(self.config.seed)

    def _evaluate(self, evaluator: Evaluator, candidate_config: dict[str, Any]) -> Candidate:
        measurement = evaluator(candidate_config)
        self.state.evaluations += 1

        metrics = measurement.summary()
        comparison = None
        candidate = Candidate(config=dict(candidate_config), measurement=measurement)

        if measurement.ok:
            score = self.scored.score(metrics)
            candidate.reasoning = (
                f"评分 {score:.4g}；指标 "
                + ", ".join(f"{k}={v:.4g}" for k, v in list(metrics.items())[:5])
            )
            if score > self.state.best_score:
                self.state.best_score = score
                self.state.best_config = dict(candidate_config)
                self.state.best_measurement = measurement
                candidate.accepted = True
                candidate.reasoning += "  ← 新的最优"
        else:
            candidate.reasoning = f"评估失败: {measurement.error}"

        self.state.history.append(candidate)
        return candidate

    def _should_stop(self) -> tuple[bool, str]:
        if self.state.iterations >= self.config.max_iterations:
            return True, "达到最大迭代次数"
        if self.state.evaluations >= self.config.max_evaluations:
            return True, "达到最大评估次数"
        elapsed = time.time() - self.state.start_time
        if elapsed >= self.config.budget_sec:
            return True, "达到时间预算"
        return False, ""

    def _generate_initial(self, space: KnobSpace, ranges: dict[str, tuple[Any, Any]]) -> list[dict[str, Any]]:
        """生成初始采样点。"""
        base = {name: space.get(name).value if space.get(name) else None
                for name in ranges}
        base = {k: v for k, v in base.items() if v is not None}

        samples = [dict(base)]
        for _ in range(max(0, self.config.initial_samples - 1)):
            samples.append(self._random_sample(space, ranges))
        return samples

    def _random_sample(
        self, space: KnobSpace, ranges: dict[str, tuple[Any, Any]]
    ) -> dict[str, Any]:
        """在缩减后的范围内随机采样。"""
        sample: dict[str, Any] = {}
        for name, (lo, hi) in ranges.items():
            knob = space.get(name)
            if knob is None:
                continue
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                if knob.unit and knob.unit.lower() in {"mb", "gb", "kb", "b"}:
                    # 内存类参数用对数采样更合理
                    lo_v, hi_v = max(1, int(lo)), max(2, int(hi))
                    sample[name] = int(math.exp(self._rng.uniform(math.log(lo_v), math.log(hi_v))))
                else:
                    sample[name] = self._rng.randint(int(lo), int(hi)) if isinstance(lo, int) else (
                        self._rng.uniform(lo, hi)
                    )
            else:
                sample[name] = knob.value
        return sample

    def search(
        self,
        space: KnobSpace,
        ranges: dict[str, tuple[Any, Any]],
        evaluator: Evaluator,
        baseline_config: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], Measurement | None]:
        """执行搜索。子类实现。"""
        raise NotImplementedError


class HillClimber(BaseSearcher):
    """爬山法。

    每次只改一个旋钮，测一次。这是 ATTUNE 和 inference-optimisation-skill
    共同采用的策略。

    好处：每次迭代可归因，噪声不会在多变量同时变动时失控。
    代价：迭代次数多。
    """

    def __init__(self, objective: Objective, config: SearchConfig | None = None):
        super().__init__(objective, config)

    def search(
        self,
        space: KnobSpace,
        ranges: dict[str, tuple[Any, Any]],
        evaluator: Evaluator,
        baseline_config: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], Measurement | None]:
        current = dict(baseline_config or {})
        for name, knob in space.knobs.items():
            current.setdefault(name, knob.value)

        current_candidate = self._evaluate(evaluator, current)
        self.state.iterations += 1

        no_improvement = 0
        while True:
            stop, reason = self._should_stop()
            if stop:
                break

            candidate_config = self._propose_neighbor(space, ranges, current)
            if candidate_config is None:
                break

            candidate = self._evaluate(evaluator, candidate_config)
            self.state.iterations += 1

            if candidate.accepted:
                current = dict(candidate_config)
                no_improvement = 0
            else:
                no_improvement += 1
                if (
                    self.config.noise_tolerance > 0
                    and no_improvement >= self.config.noise_tolerance
                ):
                    break

        return self.state.best_config, self.state.best_measurement

    def _propose_neighbor(
        self,
        space: KnobSpace,
        ranges: dict[str, tuple[Any, Any]],
        current: dict[str, Any],
    ) -> dict[str, Any] | None:
        """提出一个只改动单个旋钮的候选。

        策略：按重要性排序轮流尝试；对每个旋钮尝试一个方向；
        偶尔（探索比例）跳到另一个旋钮或做更大步长。
        """
        available = [
            name for name in ranges
            if not space.is_blacklisted(name) and space.get(name) is not None
        ]
        if not available:
            return None

        # 按得分排序，优先调整最有希望的旋钮
        ordered = sorted(
            available,
            key=lambda n: abs(_numeric(current.get(n), 0) - _numeric(ranges[n][0], 0)),
            reverse=True,
        )

        if self._rng.random() < self.config.exploration_ratio:
            knob_name = self._rng.choice(ordered)
        else:
            knob_name = ordered[0]

        knob = space.get(knob_name)
        lo, hi = ranges.get(knob_name, (knob.min_value, knob.max_value))
        current_value = _numeric(current.get(knob_name), 0)

        if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
            return None
        if lo == hi:
            return None

        # 步长：范围的 10%，并保证在合法区间内
        step = max(1, int((hi - lo) * 0.1))
        direction = 1 if self._rng.random() < 0.5 else -1
        new_value = current_value + direction * step
        new_value = max(lo, min(hi, new_value))

        if new_value == current_value:
            # 撞到边界，反方向
            new_value = current_value - direction * step
            new_value = max(lo, min(hi, new_value))
        if new_value == current_value:
            return None

        candidate = dict(current)
        candidate[knob_name] = int(new_value) if isinstance(current_value, int) else new_value
        return candidate


class BayesianOptimizer(BaseSearcher):
    """贝叶斯优化（GPTuner 的 Coarse-to-Fine BO 路线）。

    用高斯过程建模 (配置 → 性能) 曲面，采集函数用 EI（受约束版本 CEI）。

    这里用简化的 GP 实现（纯 numpy），避免引入 scikit-learn 依赖，
    同时保留核心思想：探索/利用平衡 + 约束感知。
    """

    def __init__(self, objective: Objective, config: SearchConfig | None = None):
        super().__init__(objective, config)
        self._gp: "_GaussianProcess" | None = None

    def search(
        self,
        space: KnobSpace,
        ranges: dict[str, tuple[Any, Any]],
        evaluator: Evaluator,
        baseline_config: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], Measurement | None]:
        # 初始采样
        for sample in self._generate_initial(space, ranges):
            self._evaluate(evaluator, sample)
            self.state.iterations += 1
            stop, _ = self._should_stop()
            if stop:
                break

        while True:
            stop, reason = self._should_stop()
            if stop:
                break

            candidate_config = self._propose(space, ranges)
            if candidate_config is None:
                break

            candidate = self._evaluate(evaluator, candidate_config)
            self.state.iterations += 1
            self._refit()

        return self.state.best_config, self.state.best_measurement

    def _refit(self) -> None:
        """用已有历史重新拟合 GP。"""
        samples: list[list[float]] = []
        targets: list[float] = []
        for candidate in self.state.history:
            if not candidate.measurement or not candidate.measurement.ok:
                continue
            metrics = candidate.measurement.summary()
            score = self.scored.score(metrics)
            if score <= -1e8:  # 不可行点
                continue
            vector = self._to_vector(candidate.config)
            if vector is None:
                continue
            samples.append(vector)
            targets.append(score)

        if len(samples) >= 3:
            self._gp = _GaussianProcess(samples, targets)

    def _to_vector(self, config: dict[str, Any]) -> list[float] | None:
        """把配置转成归一化向量。"""
        names = sorted(self._vector_names)
        vector = []
        for name in names:
            value = config.get(name)
            if value is None:
                return None
            lo, hi = self._vector_bounds.get(name, (0, 1))
            span = (hi - lo) or 1
            if isinstance(value, (int, float)) and isinstance(lo, (int, float)):
                vector.append((float(value) - lo) / span)
            else:
                vector.append(0.0)
        return vector

    def _propose(
        self, space: KnobSpace, ranges: dict[str, tuple[Any, Any]]
    ) -> dict[str, Any] | None:
        """用 CEI 采集函数提出候选。"""
        if self._gp is None:
            return self._random_sample(space, ranges)

        self._vector_names = list(ranges.keys())
        self._vector_bounds = {
            name: (ranges[name][0], ranges[name][1]) for name in ranges
        }

        best_config = dict(self.state.best_config)
        candidates: list[tuple[float, dict[str, Any]]] = []

        # 采样若干候选，用 CEI 选最好的
        for _ in range(20):
            sample = self._random_sample(space, ranges)
            vector = self._to_vector(sample)
            if vector is None:
                continue
            predicted, stddev = self._gp.predict(vector)
            info = self.scored.check(self._last_metrics or {})
            ei = constrained_expected_improvement(
                self.state.best_score, predicted, info
            )
            candidates.append((ei, sample))

        if not candidates:
            return None

        candidates.sort(key=lambda c: c[0], reverse=True)
        best_sample = candidates[0][1]

        # 收缩步长：基于最优配置做局部扰动，而不是完全随机
        if best_config and self._rng.random() < (1 - self.config.exploration_ratio):
            merged = dict(best_config)
            merged.update(best_sample)
            return merged
        return best_sample

    _last_metrics: dict[str, float] = field(default_factory=dict)


class _GaussianProcess:
    """简化的 GP 实现（零均值 + 平方指数核 + 常数噪声）。

    只依赖纯 Python，用于在有限评估预算下建模。
    """

    def __init__(self, samples: list[list[float]], targets: list[float], noise: float = 0.01):
        self.samples = samples
        self.targets = targets
        self.noise = noise
        self.dim = len(samples[0]) if samples else 0
        self.mean = sum(targets) / len(targets) if targets else 0.0
        self._k_inv = self._invert(self._kernel_matrix(samples, samples))

    def _kernel(self, a: list[float], b: list[float], length_scale: float = 0.3) -> float:
        if len(a) != len(b):
            return 0.0
        dist_sq = sum((x - y) ** 2 for x, y in zip(a, b))
        return math.exp(-dist_sq / (2 * length_scale ** 2))

    def _kernel_matrix(self, a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        return [[self._kernel(x, y) for y in b] for x in a]

    @staticmethod
    def _invert(matrix: list[list[float]]) -> list[list[float]]:
        """高斯消元求逆（带部分主元选取）。"""
        n = len(matrix)
        if n == 0:
            return []
        aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]

        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
            if abs(aug[pivot][col]) < 1e-12:
                continue
            aug[col], aug[pivot] = aug[pivot], aug[col]
            pivot_value = aug[col][col]
            for j in range(2 * n):
                aug[col][j] /= pivot_value
            for row in range(n):
                if row == col:
                    continue
                factor = aug[row][col]
                if factor == 0:
                    continue
                for j in range(2 * n):
                    aug[row][j] -= factor * aug[col][j]

        return [row[n:] for row in aug]

    def predict(self, x: list[float]) -> tuple[float, float]:
        """预测均值与标准差。"""
        if not self.samples:
            return self.mean, 1.0
        k_star = [self._kernel(x, s) for s in self.samples]
        centered = [t - self.mean for t in self.targets]
        mean = self.mean + sum(
            k_star[i] * sum(self._k_inv[i][j] * centered[j] for j in range(len(centered)))
            for i in range(len(k_star))
        )
        variance = max(1e-6, 1.0 - sum(
            k_star[i] * sum(self._k_inv[i][j] * k_star[j] for j in range(len(k_star)))
            for i in range(len(k_star))
        ))
        return mean, math.sqrt(variance)


def _numeric(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class RandomSearcher(BaseSearcher):
    """随机搜索——作为对照基线。

    在评估报告中作为参照组，用来证明优化算法确实优于随机。
    """

    def search(
        self,
        space: KnobSpace,
        ranges: dict[str, tuple[Any, Any]],
        evaluator: Evaluator,
        baseline_config: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], Measurement | None]:
        while True:
            stop, _ = self._should_stop()
            if stop:
                break
            sample = self._random_sample(space, ranges)
            self._evaluate(evaluator, sample)
            self.state.iterations += 1
        return self.state.best_config, self.state.best_measurement


def build_searcher(
    strategy: str,
    objective: Objective,
    config: SearchConfig | None = None,
) -> BaseSearcher:
    """按名称构造搜索器。"""
    searchers = {
        "hill_climbing": HillClimber,
        "bayesian": BayesianOptimizer,
        "random": RandomSearcher,
    }
    if strategy not in searchers:
        raise OptimizationError(
            f"未知的搜索策略: {strategy}",
            detail=f"可用: {', '.join(searchers)}",
        )
    return searchers[strategy](objective, config)
