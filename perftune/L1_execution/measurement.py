"""L1 执行层：统计稳健的测量管道。

这是整个系统的地基。设计目标：**产出的每个数字都可信到可以做决策**。

核心原则（来自 SWE-Perf / BenchBox / inference-optimisation-skill 的共同验证）：
1. 多次重复，单次结果不作数
2. 固定形状的 workload，固定打分窗口
3. 中位数 + IQR 去离群
4. 交错对照消除时间漂移
5. 噪声带显式建模，落带内不算改进

默认配置参考 SWE-Perf：每测试跑 20 次、IQR 去离群、Mann-Whitney U 检验。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..common.exceptions import MeasurementError
from ..common.stats import Comparator, ComparisonSettings, iqr_outliers, median, noise_band
from ..common.types import ComparisonResult, Measurement, Objective


@dataclass
class MeasurementPlan:
    """测量计划。"""

    repeats: int = 20
    """重复次数。少于 5 次统计检验没有意义，建议 >= 10。"""

    warmup_runs: int = 1
    """预热次数。首次运行通常有冷缓存效应，不计入统计。"""

    interleave_control: bool = True
    """是否在候选测量的前后插入基线对照运行。"""

    control_every: int = 3
    """交错对照的间隔：每 N 次候选运行插入一次基线。"""

    discard_outliers: bool = True
    """是否用 IQR 规则剔除离群样本。"""

    metric_aggregation: str = "median"
    """聚合方式：median / mean / trimmed_mean。"""

    settle_sec: float = 0.0
    """每次运行之间的静默等待，给系统恢复时间。"""

    min_success_ratio: float = 0.8
    """成功运行占比低于此值则整轮测量判为不可信。"""

    timeout_per_run: int = 3600


@dataclass
class MeasurementResult:
    """一轮测量的产出。"""

    runs: list[Measurement] = field(default_factory=list)
    """所有运行记录（含对照）。"""

    aggregated: dict[str, float] = field(default_factory=dict)
    """聚合后的指标中位数。"""

    samples: dict[str, list[float]] = field(default_factory=dict)
    """各指标的原始采样值（去离群后）。"""

    noise: dict[str, float] = field(default_factory=dict)
    """各指标的噪声带估计。"""

    outliers_dropped: dict[str, int] = field(default_factory=dict)
    """各指标剔除的离群样本数。"""

    reliable: bool = True
    reason: str = ""
    elapsed_sec: float = 0.0

    def to_measurement(self, engine=None) -> Measurement:
        """封装成标准 Measurement，供比较器使用。"""
        last = self.runs[-1] if self.runs else None
        return Measurement(
            run_id=f"agg-{int(time.time() * 1000)}",
            engine=last.engine if last else engine,
            metrics=dict(self.aggregated),
            samples={k: list(v) for k, v in self.samples.items()},
            config_snapshot=last.config_snapshot if last else {},
            duration_sec=self.elapsed_sec,
            ok=self.reliable,
            error=self.reason,
        )


class MeasurementPipeline:
    """测量管道。

    用法：
        pipeline = MeasurementPipeline(MeasurementPlan(repeats=20))
        result = pipeline.measure(engine, spec)
        result.aggregated["throughput"]  # 可信的中位数
        result.noise["throughput"]       # 噪声带
    """

    def __init__(self, plan: MeasurementPlan | None = None):
        self.plan = plan or MeasurementPlan()
        self._control_factory: Callable[[], LoadTestSpec] | None = None

    def set_control_factory(self, factory: Callable[[], LoadTestSpec]) -> None:
        """设置对照运行的规格工厂。

        对照运行使用基线配置，与候选配置交替执行，用于消除时间维度的环境漂移。
        """
        self._control_factory = factory

    # ---------- 核心测量 ----------

    def measure(
        self,
        engine,
        spec,
        on_run: Callable[[Measurement, int], None] | None = None,
    ) -> MeasurementResult:
        """执行完整测量流程。"""
        started = time.time()
        runs: list[Measurement] = []

        # 1. 预热（不计入统计）
        for _ in range(max(0, self.plan.warmup_runs)):
            warm = engine.run(spec)
            runs.append(warm)

        # 2. 正式重复
        # 注意：只有"候选规格"的运行才计入统计样本池。
        # 预热运行（冷缓存）和交错对照运行（基线配置）都只进 runs，
        # 不进 samples——否则会把基线数据和冷启动噪声混进候选的统计里。
        statistical_runs: list[Measurement] = []

        for i in range(self.plan.repeats):
            if (
                self.plan.interleave_control
                and self._control_factory
                and self.plan.control_every > 0
                and i > 0
                and i % self.plan.control_every == 0
            ):
                control_spec = self._control_factory()
                control = engine.run(control_spec)
                runs.append(control)
                if on_run:
                    on_run(control, len(runs) - 1)

            measurement = engine.run(spec)
            runs.append(measurement)
            statistical_runs.append(measurement)
            if on_run:
                on_run(measurement, len(runs) - 1)

            if self.plan.settle_sec:
                time.sleep(self.plan.settle_sec)

        # 3. 过滤失败运行
        successful = [r for r in statistical_runs if r.ok]
        failed = [r for r in statistical_runs if not r.ok]

        if not successful:
            reason = "所有运行均失败"
            if failed:
                reason += f": {failed[0].error}"
            return MeasurementResult(
                runs=runs, reliable=False, reason=reason, elapsed_sec=time.time() - started
            )

        success_ratio = len(successful) / max(1, len(statistical_runs))
        if success_ratio < self.plan.min_success_ratio:
            return MeasurementResult(
                runs=runs,
                reliable=False,
                reason=f"成功运行占比 {success_ratio:.0%} 低于阈值 {self.plan.min_success_ratio:.0%}",
                elapsed_sec=time.time() - started,
            )

        # 4. 聚合与去离群
        aggregated, samples, noise, dropped = self._aggregate(successful)

        result = MeasurementResult(
            runs=runs,
            aggregated=aggregated,
            samples=samples,
            noise=noise,
            outliers_dropped=dropped,
            reliable=True,
            elapsed_sec=time.time() - started,
        )
        return result

    def _aggregate(
        self, runs: list[Measurement]
    ) -> tuple[dict[str, float], dict[str, list[float]], dict[str, float], dict[str, int]]:
        all_metrics: set[str] = set()
        for r in runs:
            all_metrics |= set(r.metrics)

        aggregated: dict[str, float] = {}
        samples: dict[str, list[float]] = {}
        noise: dict[str, float] = {}
        dropped: dict[str, int] = {}

        for metric in sorted(all_metrics):
            values = [r.metrics[metric] for r in runs if metric in r.metrics]
            if not values:
                continue

            if self.plan.discard_outliers and len(values) >= 4:
                kept, outliers = iqr_outliers(values)
                dropped[metric] = len(outliers)
            else:
                kept = values

            samples[metric] = list(kept)
            aggregated[metric] = self._aggregate_values(kept)
            noise[metric] = noise_band(kept)

        return aggregated, samples, noise, dropped

    def _aggregate_values(self, values: list[float]) -> float:
        if not values:
            return 0.0
        if self.plan.metric_aggregation == "mean":
            return sum(values) / len(values)
        if self.plan.metric_aggregation == "trimmed_mean":
            if len(values) < 4:
                return median(values)
            ordered = sorted(values)
            trimmed = ordered[1:-1]
            return sum(trimmed) / len(trimmed)
        return median(values)

    # ---------- 单次快速测量 ----------

    def quick_measure(self, engine, spec) -> Measurement:
        """单次测量，仅用于冒烟验证，不用于决策。"""
        return engine.run(spec)


def compare_results(
    baseline: MeasurementResult,
    candidate: MeasurementResult,
    objective: Objective,
    settings: ComparisonSettings | None = None,
) -> ComparisonResult:
    """比较两轮测量结果。"""
    comparator = Comparator(settings)
    return comparator.compare(
        baseline.to_measurement(),
        candidate.to_measurement(),
        objective,
    )


def validate_measurement(result: MeasurementResult) -> None:
    """校验测量结果是否可用于决策。"""
    if not result.reliable:
        raise MeasurementError(f"测量结果不可信: {result.reason}")
    if not result.aggregated:
        raise MeasurementError("测量结果为空")
    for metric, values in result.samples.items():
        if len(values) < 3:
            raise MeasurementError(
                f"指标 {metric} 的采样样本不足（{len(values)} 个），"
                "统计检验至少需要 3 个，建议 10 个以上"
            )


def report_noise(result: MeasurementResult) -> dict[str, Any]:
    """生成噪声报告——用于让用户知道"多小的差异才有意义"。"""
    out: dict[str, Any] = {}
    for metric, band in result.noise.items():
        median_value = result.aggregated.get(metric, 0.0)
        rel = (band / abs(median_value) * 100.0) if median_value else 0.0
        out[metric] = {
            "median": median_value,
            "noise_band": band,
            "relative_noise_pct": rel,
            "samples": len(result.samples.get(metric, [])),
            "outliers_dropped": result.outliers_dropped.get(metric, 0),
        }
    return out
