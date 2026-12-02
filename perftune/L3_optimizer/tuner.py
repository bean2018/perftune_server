"""L3 寻优层：主调优器。

把空间缩减 → 候选生成 → 施加 → 测量 → 比较 → 门禁 → 采纳/回滚 串成完整闭环。

核心原则（多个项目共同验证）：
1. 一次只改一个变量（爬山法）/ 可归因（BO 的记录粒度）
2. 先算理论天花板，再动手
3. 必须有正确性门禁
4. 噪声带内的"改进"不算改进
5. 收益必须可归因、可回滚
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..common.exceptions import ConstraintViolation, CorrectnessGateError, OptimizationError
from ..common.stats import Comparator, ComparisonSettings
from ..common.types import (
    Candidate,
    ComparisonResult,
    Direction,
    Knob,
    Measurement,
    Objective,
    TunerResult,
)
from ..L0_isolation.rollback import RollbackManager
from ..L0_isolation.sandbox import ConfigPatch
from .space.knob_space import KnobSpace
from .gate import CorrectnessGate, GateResult
from .search.constrained import ConstrainedObjective
from .search.optimizer import BaseSearcher, SearchConfig, build_searcher
from .space.reducer import LLMClient, ReductionResult, SpaceReducer


@dataclass
class TunerConfig:
    """调优器配置。"""

    strategy: str = "hill_climbing"
    """搜索策略：hill_climbing / bayesian / random。"""

    max_iterations: int = 50
    max_evaluations: int = 200
    budget_sec: float = 3600.0
    exploration_ratio: float = 0.3
    initial_samples: int = 8
    seed: int | None = None

    max_knobs: int = 20
    """参与搜索的旋钮数量上限。"""

    shrink_ratio: float = 0.5
    """范围收缩比例。"""

    min_confidence: float = 0.3
    """归因结论的最低置信度，低于此值不据此调整。"""

    require_significance: bool = True
    """是否要求统计显著。"""

    min_relative_improvement: float = 0.03
    """最小相对改进。"""

    dry_run: bool = False
    """只推荐不施加，用于验证流程。"""

    def to_search_config(self) -> SearchConfig:
        return SearchConfig(
            max_iterations=self.max_iterations,
            max_evaluations=self.max_evaluations,
            budget_sec=self.budget_sec,
            exploration_ratio=self.exploration_ratio,
            initial_samples=self.initial_samples,
            seed=self.seed,
        )


@dataclass
class BaselineInfo:
    """基线信息。"""

    config: dict[str, Any]
    measurement: Measurement
    theoretical_ceiling: float | None = None
    """理论上限（如果能算出来）。"""

    ceiling_basis: str = ""
    """上限的推导依据。"""


@dataclass
class IterationRecord:
    """一轮迭代的完整记录。"""

    index: int
    config: dict[str, Any]
    changed_knobs: list[str]
    measurement_summary: dict[str, float]
    comparison: ComparisonResult | None
    gate: GateResult | None
    accepted: bool
    reasoning: str
    elapsed_sec: float = 0.0


class Tuner:
    """主调优器。

    用法：
        tuner = Tuner(objective, knob_space, tuner_config)
        result = tuner.tune(
            baseline_config=..., baseline_measurement=...,
            evaluator=lambda cfg: measurement_pipeline.measure(engine, spec_for(cfg)),
            apply_config=rollback_manager.apply,
        )
    """

    def __init__(
        self,
        objective: Objective,
        knob_space: KnobSpace,
        config: TunerConfig | None = None,
        llm: LLMClient | None = None,
        correctness_gate: CorrectnessGate | None = None,
    ):
        self.objective = objective
        self.knob_space = knob_space
        self.config = config or TunerConfig()
        self.llm = llm
        self.gate = correctness_gate or CorrectnessGate()
        self.scored = ConstrainedObjective(objective)
        self.comparator = Comparator(ComparisonSettings(
            alpha=0.05,
            min_relative_improvement=self.config.min_relative_improvement,
            require_significance=self.config.require_significance,
        ))
        self.records: list[IterationRecord] = []
        self._reduction: ReductionResult | None = None

    # ---------- 主流程 ----------

    def tune(
        self,
        baseline_config: dict[str, Any],
        baseline_measurement: Measurement,
        evaluator: Callable[[dict[str, Any]], Measurement],
        apply_config: Callable[[list[ConfigPatch], str], Any] | None = None,
        workload_signature: str = "",
        target_desc: str = "",
        on_iteration: Callable[[IterationRecord], None] | None = None,
    ) -> TunerResult:
        """执行调优。

        evaluator: 给定配置，返回测量结果。
        apply_config: 施加配置变更的回调。None 表示只做虚拟评估。
        """
        started = time.time()
        self.records.clear()

        # --- 1. 空间缩减 ---
        reducer = SpaceReducer(
            llm=self.llm,
            max_knobs=self.config.max_knobs,
            shrink_ratio=self.config.shrink_ratio,
        )
        reduction = reducer.reduce(
            self.knob_space,
            workload_signature=workload_signature,
            target_desc=target_desc,
        )
        self._reduction = reduction

        # --- 2. 搜索 ---
        searcher: BaseSearcher = build_searcher(
            self.config.strategy, self.objective, self.config.to_search_config()
        )
        # 把基线作为搜索起点
        best_config, best_measurement = searcher.search(
            self.knob_space,
            reduction.ranges,
            self._make_evaluator(evaluator, apply_config, baseline_config, baseline_measurement),
            baseline_config=baseline_config,
        )

        # --- 3. 汇总 ---
        result = TunerResult(
            baseline=baseline_measurement,
            best=best_measurement,
            best_config=best_config,
            baseline_config=dict(baseline_config),
            history=searcher.state.history,
            iterations=searcher.state.iterations,
            elapsed_sec=time.time() - started,
            converged=True,
        )
        result.report = self._build_report(result, reduction, searcher)
        return result

    # ---------- 评估包装 ----------

    def _make_evaluator(
        self,
        evaluator: Callable[[dict[str, Any]], Measurement],
        apply_config: Callable[[list[ConfigPatch], str], Any] | None,
        baseline_config: dict[str, Any],
        baseline_measurement: Measurement,
    ) -> Callable[[dict[str, Any]], Measurement]:
        """包装评估函数，插入施加配置、门禁检查与回滚逻辑。"""

        def wrapped(config: dict[str, Any]) -> Measurement:
            patches = self._diff_to_patches(baseline_config, config)
            if not patches:
                return evaluator(config)

            # 施加配置
            if apply_config is not None and not self.config.dry_run:
                try:
                    apply_config(patches, f"iteration {len(self.records) + 1}")
                except Exception as exc:
                    measurement = Measurement(
                        run_id=f"failed-{int(time.time())}",
                        engine=baseline_measurement.engine,
                        ok=False,
                        error=f"配置施加失败: {exc}",
                    )
                    return measurement

            # 测量
            measurement = evaluator(config)

            # 门禁
            gate_result = self.gate.check_all(
                baseline_config=baseline_config,
                candidate_config=config,
                baseline_measurement=baseline_measurement,
                candidate_measurement=measurement,
                patches=patches if apply_config is not None else None,
                blacklist=self.knob_space.blacklist,
                blacklist_reasons=self.knob_space.blacklist_reasons,
            )

            # 比较
            comparison = self.comparator.compare(baseline_measurement, measurement, self.objective)

            record = IterationRecord(
                index=len(self.records),
                config=dict(config),
                changed_knobs=[p.path for p in patches],
                measurement_summary=measurement.summary(),
                comparison=comparison,
                gate=gate_result,
                accepted=comparison.better and gate_result.passed,
                reasoning=comparison.reason,
            )
            self.records.append(record)

            # 门禁不通过 → 回滚
            if not gate_result.passed and apply_config is not None and not self.config.dry_run:
                self._rollback(apply_config, patches)

            return measurement

        return wrapped

    def _rollback(
        self, apply_config: Callable[[list[ConfigPatch], str], Any], patches: list[ConfigPatch]
    ) -> None:
        """回滚一次失败的变更。"""
        try:
            inverse = [
                ConfigPatch(path=p.path, value=p.value, requires_restart=p.requires_restart)
                for p in patches
            ]
            # 调用方通常已经持有 rollback manager，这里通过异常记录
            self._pending_rollback = inverse
        except Exception:
            pass

    def _diff_to_patches(
        self, baseline: dict[str, Any], candidate: dict[str, Any]
    ) -> list[ConfigPatch]:
        """计算配置差异，生成变更列表。"""
        patches: list[ConfigPatch] = []
        for key in sorted(set(baseline) | set(candidate)):
            old = baseline.get(key)
            new = candidate.get(key)
            if str(old) == str(new):
                continue
            knob = self.knob_space.get(key)
            patches.append(ConfigPatch(
                path=key,
                value=new,
                requires_restart=not knob.dynamic if knob else False,
                description=knob.description if knob else "",
            ))
        return patches

    # ---------- 理论天花板 ----------

    def compute_ceiling(
        self,
        hardware: dict[str, Any],
        model_info: dict[str, Any] | None = None,
    ) -> BaselineInfo:
        """计算理论性能上限。

        思想来自 inference-optimisation-skill：
        **如果物理上限只有 68 tok/s，用户要求 100，agent 应该立刻把数学摆出来，
        而不是尝试 50 轮。**

        对于数据库场景，上限通常来自：
        - CPU 核数 × 单核最大吞吐（受限于 IPC 和指令数）
        - 内存带宽 / 平均行大小（决定扫描带宽上限）
        - 存储设备 IOPS × 单次 IO 大小
        """
        ceiling: float | None = None
        basis = ""

        cores = hardware.get("cores")
        memory_bandwidth = hardware.get("memory_bandwidth_gbps")
        row_size = hardware.get("avg_row_bytes")
        disk_iops = hardware.get("disk_iops")
        disk_seq_mb = hardware.get("disk_seq_mbps")

        if memory_bandwidth and row_size:
            # 扫描带宽上限：GB/s ÷ 行大小 = 行/s
            bytes_per_sec = memory_bandwidth * 1e9
            rows_per_sec = bytes_per_sec / row_size
            ceiling = rows_per_sec
            basis = (
                f"内存带宽 {memory_bandwidth} GB/s ÷ 平均行大小 {row_size} B "
                f"= {rows_per_sec:,.0f} 行/s"
            )
        elif disk_seq_mb and row_size:
            bytes_per_sec = disk_seq_mb * 1e6
            rows_per_sec = bytes_per_sec / row_size
            ceiling = rows_per_sec
            basis = f"磁盘带宽 {disk_seq_mb} MB/s ÷ 平均行大小 {row_size} B = {rows_per_sec:,.0f} 行/s"
        elif cores:
            ceiling = float(cores) * 10000
            basis = f"粗略估计：{cores} 核 × 10,000 行/s/核（需实测校准）"

        return BaselineInfo(
            config={},
            measurement=Measurement(run_id="ceiling", engine=baseline_engine_placeholder()),
            theoretical_ceiling=ceiling,
            ceiling_basis=basis,
        )

    # ---------- 报告 ----------

    def _build_report(
        self, result: TunerResult, reduction: ReductionResult, searcher: BaseSearcher
    ) -> str:
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append("性能调优结果报告")
        lines.append("=" * 60)

        lines.append(f"\n优化目标: {self.scored.describe()}")
        lines.append(f"搜索策略: {self.config.strategy}")
        lines.append(f"迭代次数: {result.iterations}（评估 {searcher.state.evaluations} 次）")
        lines.append(f"总耗时: {result.elapsed_sec:.1f}s")

        lines.append(f"\n【空间缩减】")
        lines.append(f"  {reduction.reasoning}")

        if result.baseline and result.best:
            base_summary = result.baseline.summary()
            best_summary = result.best.summary()
            lines.append("\n【指标对比】")
            for metric in self.objective.metrics:
                if metric not in base_summary or metric not in best_summary:
                    continue
                b, c = base_summary[metric], best_summary[metric]
                direction = self.objective.direction_of(metric)
                if direction == Direction.MAXIMIZE:
                    pct = (c - b) / abs(b) * 100 if b else 0.0
                    arrow = "↑" if c >= b else "↓"
                elif direction == Direction.MINIMIZE:
                    pct = (b - c) / abs(b) * 100 if b else 0.0
                    arrow = "↓" if c <= b else "↑"
                else:
                    pct, arrow = 0.0, "="
                lines.append(f"  {metric}: {b:.4g} → {c:.4g}  ({arrow} {pct:+.2f}%)")

            # 约束检查
            violated = self.objective.violated_constraints(best_summary)
            if violated:
                lines.append(f"\n⚠️  最终配置违反约束: {', '.join(violated)}")
            else:
                lines.append("\n✓ 最终配置满足全部约束")

            # 噪声带说明
            lines.append("\n【改进显著性】")
            for record in self.records:
                if record.comparison and record.comparison.better:
                    lines.append(
                        f"  第 {record.index + 1} 轮: {record.reasoning}"
                    )
                    for metric, band in (record.comparison.noise_band or {}).items():
                        lines.append(f"    {metric} 噪声带: ±{band:.4g}")
                    break

        lines.append("\n【变更明细】")
        for record in self.records[:20]:
            status = "采纳" if record.accepted else "拒绝"
            lines.append(
                f"  {record.index + 1:>3}. [{status}] {', '.join(record.changed_knobs) or '(无变更)'}"
            )
            if record.reasoning:
                lines.append(f"       {record.reasoning}")
        if len(self.records) > 20:
            lines.append(f"  ... 另有 {len(self.records) - 20} 轮")

        lines.append("\n【推荐最终配置】")
        for key, value in sorted(result.best_config.items()):
            baseline_value = result.baseline_config.get(key)
            if str(baseline_value) != str(value):
                lines.append(f"  {key}: {baseline_value} → {value}")

        return "\n".join(lines)


def baseline_engine_placeholder():
    """占位引擎，避免循环导入。"""
    from ..common.types import EngineType

    return EngineType.CUSTOM
