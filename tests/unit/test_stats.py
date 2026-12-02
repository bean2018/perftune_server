"""统计模块测试——这是整个系统的地基，必须可靠。"""

from __future__ import annotations

import random

import pytest

from perftune.common.stats import (
    Comparator,
    ComparisonSettings,
    bootstrap_ci,
    iqr_outliers,
    mann_whitney_u,
    mad,
    median,
    noise_band,
    percentile,
)
from perftune.common.types import Direction, Measurement, Objective


class TestBasicStats:
    def test_median_odd_and_even(self):
        assert median([3, 1, 2]) == 2
        assert median([4, 1, 3, 2]) == 2.5

    def test_percentile(self):
        values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        assert percentile(values, 50) == 5.5
        assert percentile(values, 0) == 1
        assert percentile(values, 100) == 10

    def test_iqr_removes_outliers(self):
        values = [10, 11, 12, 13, 14, 15, 100]
        kept, dropped = iqr_outliers(values)
        assert len(dropped) == 1
        assert 100 not in kept
        assert len(kept) == 6

    def test_iqr_keeps_small_samples(self):
        values = [1, 2, 3]
        kept, dropped = iqr_outliers(values)
        assert dropped == []
        assert kept == values

    def test_mad_resistant_to_outlier(self):
        clean = [10, 11, 12, 11, 10]
        dirty = clean + [1000]
        assert mad(clean) == 1
        # MAD 应当几乎不受离群点影响
        assert mad(dirty) < 5

    def test_noise_band_scales_with_variance(self):
        stable = [100, 101, 99, 100, 102, 98, 100, 101, 99, 100]
        noisy = [100, 130, 70, 110, 90, 140, 80, 120, 60, 100]
        assert noise_band(noisy) > noise_band(stable) * 3


class TestMannWhitney:
    def test_identical_samples_not_significant(self):
        a = [10, 11, 12, 11, 10, 12]
        b = [10, 11, 12, 11, 10, 12]
        _, p = mann_whitney_u(a, b)
        assert p > 0.05

    def test_clearly_different_samples_significant(self):
        a = [100, 102, 101, 103, 99, 100]
        b = [200, 202, 201, 203, 199, 200]
        _, p = mann_whitney_u(a, b)
        assert p < 0.05

    def test_insufficient_samples_not_significant(self):
        _, p = mann_whitney_u([1, 2], [1, 2])
        assert p == 1.0

    def test_bootstrap_ci_brackets_mean(self):
        values = [10, 12, 11, 13, 9, 10, 14, 11, 12, 10]
        lo, hi = bootstrap_ci(values, seed=42)
        assert lo <= sum(values) / len(values) <= hi


def make_measurement(
    samples: list[float], metric: str = "throughput", **kwargs
) -> Measurement:
    return Measurement(
        run_id=kwargs.pop("run_id", "test"),
        engine=kwargs.pop("engine", "sysbench"),
        metrics={metric: median(samples)},
        samples={metric: samples},
        **kwargs,
    )


class TestComparator:
    def setup_method(self):
        self.objective = Objective(
            metrics=("throughput",),
            directions=(Direction.MAXIMIZE,),
        )
        self.comparator = Comparator(ComparisonSettings())

    def test_clear_improvement_accepted(self):
        baseline = make_measurement([100, 101, 99, 100, 102, 98, 100, 101])
        candidate = make_measurement([150, 151, 149, 150, 152, 148, 150, 151])
        result = self.comparator.compare(baseline, candidate, self.objective)
        assert result.better is True
        assert result.improvement_ratio["throughput"] > 0.4

    def test_noise_only_change_rejected(self):
        """关键场景：漂移级别的差异不算改进。"""
        baseline = make_measurement([100, 102, 98, 101, 99, 103, 97, 100])
        candidate = make_measurement([101, 103, 99, 102, 100, 104, 98, 101])
        result = self.comparator.compare(baseline, candidate, self.objective)
        assert result.better is False
        assert result.within_noise is True

    def test_constraint_violation_rejected(self):
        """不满足约束的更快结果必须拒绝——这是极致优化的底线。"""
        objective = Objective(
            metrics=("throughput",),
            directions=(Direction.MAXIMIZE,),
            constraints={"p99_latency_ms": 50.0},
        )
        baseline = Measurement(
            run_id="b", engine="sysbench",
            metrics={"throughput": 100.0, "p99_latency_ms": 40.0},
            samples={"throughput": [100, 101, 99], "p99_latency_ms": [40, 41, 39]},
        )
        candidate = Measurement(
            run_id="c", engine="sysbench",
            metrics={"throughput": 200.0, "p99_latency_ms": 80.0},
            samples={"throughput": [200, 201, 199], "p99_latency_ms": [80, 81, 79]},
        )
        result = self.comparator.compare(baseline, candidate, objective)
        assert result.better is False
        assert "约束" in result.reason

    def test_min_improvement_threshold(self):
        comparator = Comparator(ComparisonSettings(min_relative_improvement=0.10))
        baseline = make_measurement([100, 100, 100, 100, 100, 100])
        candidate = make_measurement([105, 105, 105, 105, 105, 105])
        result = comparator.compare(baseline, candidate, self.objective)
        assert result.better is False
        assert "低于阈值" in result.reason

    def test_latency_minimization_direction(self):
        objective = Objective(
            metrics=("p99_latency_ms",),
            directions=(Direction.MINIMIZE,),
        )
        baseline = make_measurement([100, 101, 99, 100], metric="p99_latency_ms")
        candidate = make_measurement([50, 51, 49, 50], metric="p99_latency_ms")
        result = self.comparator.compare(baseline, candidate, objective)
        assert result.better is True
        assert result.improvement_ratio["p99_latency_ms"] > 0.4

    def test_missing_metric_handled(self):
        baseline = make_measurement([100, 101, 99])
        candidate = make_measurement([200, 201, 199])
        # 候选缺少 constraint 指标
        objective = Objective(
            metrics=("throughput",), constraints={"p99_latency_ms": 50.0}
        )
        result = self.comparator.compare(baseline, candidate, objective)
        assert result.better is False

    def test_large_effect_overrides_small_sample_pvalue(self):
        """样本量小时 p 值不可靠，但效应量巨大时仍应接受改进。"""
        baseline = make_measurement([100, 101, 99])
        candidate = make_measurement([200, 201, 199])
        result = self.comparator.compare(baseline, candidate, self.objective)
        # 改进是噪声带的数十倍，明显是真改进
        assert result.better is True

    def test_small_effect_rejected_even_if_significant(self):
        """效应量很小时，即使统计显著也不值得采纳（收益太小风险不划算）。"""
        comparator = Comparator(ComparisonSettings(
            require_significance=False, min_relative_improvement=0.10
        ))
        baseline = make_measurement([100, 100, 100, 100, 100, 100])
        candidate = make_measurement([105, 105, 105, 105, 105, 105])
        result = comparator.compare(baseline, candidate, self.objective)
        assert result.better is False
        assert "低于阈值" in result.reason

    def test_effect_size_gate_blocks_small_effect_with_weak_pvalue(self):
        """p 不显著且效应量低于门槛 → 必须拒绝（无法区分真改进与漂移）。"""
        comparator = Comparator(ComparisonSettings(effect_size_gate=100.0))
        # 两组样本高度重叠 → p 值不显著；差异幅度也很小 → 效应量远低于门槛
        baseline = make_measurement([100, 101, 99, 100, 102, 98, 101, 99])
        candidate = make_measurement([101, 100, 102, 99, 101, 100, 102, 100])
        result = comparator.compare(baseline, candidate, self.objective)
        assert result.better is False


class TestMeasurementSummary:
    def test_summary_uses_median_of_samples(self):
        m = make_measurement([10, 20, 30, 100])
        assert m.median("throughput") == 25.0
        assert m.summary()["throughput"] == 25.0

    def test_falls_back_to_metrics_when_no_samples(self):
        m = Measurement(
            run_id="x", engine="sysbench",
            metrics={"throughput": 42.0}, samples={},
        )
        assert m.median("throughput") == 42.0
