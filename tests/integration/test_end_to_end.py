"""端到端集成测试。

用假压测引擎跑通完整闭环：
    空间缩减 → 搜索 → 施加配置 → 测量 → 比较 → 门禁 → 报告

不依赖真实的 MySQL / sysbench，纯内存验证架构正确性。
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from perftune.common.stats import Comparator, ComparisonSettings
from perftune.common.types import (
    Direction,
    EngineType,
    Knob,
    Measurement,
    Objective,
    TargetType,
)
from perftune.L0_isolation.rollback import RollbackManager
from perftune.L0_isolation.sandbox import ConfigPatch, LocalProcessStrategy
from perftune.L1_execution.measurement import (
    MeasurementPipeline,
    MeasurementPlan,
    compare_results,
)
from perftune.L3_optimizer.gate import CorrectnessGate
from perftune.L3_optimizer.space.knob_space import KnobSpace
from perftune.L3_optimizer.tuner import Tuner, TunerConfig


class FakeEngine:
    """假压测引擎。

    模拟"某个旋钮调大后吞吐提升"的行为，并加入可控噪声。
    """

    engine_type = EngineType.CUSTOM

    def __init__(self, optimal_knob: str = "knob_a", noise: float = 0.01):
        self.optimal_knob = optimal_knob
        self.noise = noise
        self.applied: dict[str, object] = {}
        self.run_count = 0

    def is_available(self) -> bool:
        return True

    def run(self, spec, run_id: str = "") -> Measurement:
        self.run_count += 1
        value = self.applied.get("knob_a", 100)
        # knob_a 越大吞吐越高，但有上限
        base = 100.0 + (float(value) - 100.0) * 0.5
        jitter = self.noise * base * random.gauss(0, 1)
        throughput = max(1.0, base + jitter)
        samples = [throughput]
        return Measurement(
            run_id=run_id or f"fake-{self.run_count}",
            engine=EngineType.CUSTOM,
            metrics={"throughput": throughput},
            samples={"throughput": samples},
            config_snapshot=dict(self.applied),
            ok=True,
        )


def build_space() -> KnobSpace:
    space = KnobSpace(target=TargetType.MYSQL)
    space.add(Knob(name="knob_a", value=100, min_value=10, max_value=1000, group="perf"))
    space.add(Knob(name="knob_b", value=100, min_value=10, max_value=1000, group="perf"))
    space.add(Knob(name="knob_c", value=100, min_value=10, max_value=1000, group="mem"))
    for i in range(20):
        space.add(Knob(name=f"noise_{i}", value=100, min_value=10, max_value=1000,
                      group=f"g{i % 4}"))
    return space


class TestMeasurementPipeline:
    def test_repeats_and_aggregates(self):
        engine = FakeEngine(noise=0.02)
        spec = None
        pipeline = MeasurementPipeline(MeasurementPlan(repeats=10, warmup_runs=1))
        result = pipeline.measure(engine, spec)
        assert result.reliable is True
        assert len(result.runs) == 11  # 10 正式 + 1 预热
        assert "throughput" in result.aggregated
        # 预热运行不得污染统计样本池
        assert len(result.samples["throughput"]) == 10

    def test_control_runs_excluded_from_samples(self):
        """交错对照运行是基线配置，不能混进候选的统计样本。"""
        engine = FakeEngine(noise=0.02)
        pipeline = MeasurementPipeline(MeasurementPlan(
            repeats=6, warmup_runs=0, interleave_control=True, control_every=2
        ))
        pipeline.set_control_factory(lambda: None)
        result = pipeline.measure(engine, None)
        # runs 含全部运行（含对照），samples 只含候选（且可能因 IQR 去离群更少）
        assert len(result.runs) > len(result.samples["throughput"])
        assert len(result.samples["throughput"]) <= 6
        assert len(result.samples["throughput"]) >= 4

    def test_failure_detected(self):
        class BrokenEngine(FakeEngine):
            def run(self, spec, run_id=""):
                return Measurement(run_id="x", engine=EngineType.CUSTOM,
                                   ok=False, error="压测崩溃")

        pipeline = MeasurementPipeline(MeasurementPlan(repeats=3, warmup_runs=0))
        result = pipeline.measure(BrokenEngine(), None)
        assert result.reliable is False
        assert "崩溃" in result.reason


class TestEndToEndTuning:
    def test_full_loop_finds_improvement(self, tmp_path: Path):
        """完整闭环：应当找到让 knob_a 变大的配置。"""
        random.seed(42)

        config_file = tmp_path / "my.cnf"
        config_file.write_text("knob_a=100\nknob_b=100\n", encoding="utf-8")

        strategy = LocalProcessStrategy(
            workdir=tmp_path / "iso", config_paths=[str(config_file)]
        )
        manager = RollbackManager(strategy, state_dir=tmp_path / "state")
        manager.begin_session("e2e")

        engine = FakeEngine(noise=0.005)

        def evaluator(config: dict) -> Measurement:
            # 模拟施加配置后引擎看到新值
            engine.applied = dict(config)
            pipeline = MeasurementPipeline(
                MeasurementPlan(repeats=5, warmup_runs=0, interleave_control=False)
            )
            result = pipeline.measure(engine, None)
            return result.to_measurement()

        def apply_config(patches: list[ConfigPatch], reason: str):
            return manager.apply(patches, reason=reason)

        objective = Objective(
            metrics=("throughput",),
            directions=(Direction.MAXIMIZE,),
        )
        tuner = Tuner(
            objective=objective,
            knob_space=build_space(),
            config=TunerConfig(
                strategy="hill_climbing",
                max_iterations=8,
                max_evaluations=20,
                max_knobs=3,
                require_significance=False,
                min_relative_improvement=0.01,
                seed=1,
            ),
            correctness_gate=CorrectnessGate(),
        )

        result = tuner.tune(
            baseline_config={"knob_a": 100, "knob_b": 100},
            baseline_measurement=evaluator({"knob_a": 100, "knob_b": 100}),
            evaluator=evaluator,
            apply_config=apply_config,
        )

        assert result.iterations > 0
        assert result.best is not None
        # 应当找到比基线更好的配置
        assert result.best.summary()["throughput"] > 100.0
        # 报告应当包含关键信息
        assert "性能调优结果报告" in result.report
        assert "空间缩减" in result.report

    def test_blacklist_prevents_dangerous_change(self, tmp_path: Path):
        """黑名单参数绝不能被改动。"""
        space = build_space()
        space.blacklist_knob("knob_b", "测试用黑名单")

        random.seed(1)
        engine = FakeEngine(noise=0.005)

        def evaluator(config: dict) -> Measurement:
            engine.applied = dict(config)
            pipeline = MeasurementPipeline(
                MeasurementPlan(repeats=3, warmup_runs=0, interleave_control=False)
            )
            return pipeline.measure(engine, None).to_measurement()

        tuner = Tuner(
            objective=Objective(metrics=("throughput",), directions=(Direction.MAXIMIZE,)),
            knob_space=space,
            config=TunerConfig(
                strategy="hill_climbing", max_iterations=10, max_knobs=5,
                require_significance=False, min_relative_improvement=0.001, seed=2,
            ),
        )

        result = tuner.tune(
            baseline_config={"knob_a": 100, "knob_b": 100},
            baseline_measurement=evaluator({"knob_a": 100, "knob_b": 100}),
            evaluator=evaluator,
            apply_config=None,
        )

        for record in tuner.records:
            assert "knob_b" not in record.changed_knobs

    def test_constraint_blocks_faster_but_violating_config(self, tmp_path: Path):
        """违反约束的更快结果必须被拒绝。"""
        random.seed(7)
        engine = FakeEngine(noise=0.001)

        def evaluator(config: dict) -> Measurement:
            engine.applied = dict(config)
            value = float(config.get("knob_a", 100))
            throughput = 100.0 + (value - 100.0) * 0.5
            latency = 10.0 + (value - 100.0) * 0.2  # 随吞吐一起变差
            return Measurement(
                run_id="x", engine=EngineType.CUSTOM,
                metrics={"throughput": throughput, "p99_latency_ms": latency},
                samples={
                    "throughput": [throughput] * 5,
                    "p99_latency_ms": [latency] * 5,
                },
                ok=True,
            )

        objective = Objective(
            metrics=("throughput",),
            directions=(Direction.MAXIMIZE,),
            constraints={"p99_latency_ms": 50.0},
        )
        tuner = Tuner(
            objective=objective,
            knob_space=build_space(),
            config=TunerConfig(
                strategy="hill_climbing", max_iterations=12, max_knobs=3,
                require_significance=False, min_relative_improvement=0.001, seed=3,
            ),
        )

        tuner.tune(
            baseline_config={"knob_a": 100},
            baseline_measurement=evaluator({"knob_a": 100}),
            evaluator=evaluator,
            apply_config=None,
        )

        # 所有被采纳的候选都必须满足约束
        for record in tuner.records:
            if record.accepted:
                assert record.measurement_summary["p99_latency_ms"] <= 50.0


class TestComparisonInLoop:
    def test_noise_only_change_not_accepted(self):
        baseline = Measurement(
            run_id="b", engine=EngineType.CUSTOM,
            metrics={"throughput": 100.0},
            samples={"throughput": [100, 102, 98, 101, 99, 103, 97, 100]},
        )
        candidate = Measurement(
            run_id="c", engine=EngineType.CUSTOM,
            metrics={"throughput": 101.0},
            samples={"throughput": [101, 103, 99, 102, 100, 104, 98, 101]},
        )
        objective = Objective(metrics=("throughput",), directions=(Direction.MAXIMIZE,))
        comparator = Comparator(ComparisonSettings())
        result = comparator.compare(baseline, candidate, objective)
        assert result.better is False
        assert result.within_noise is True
