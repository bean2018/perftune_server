"""具体 Copilot 实现。

覆盖性能测试生命周期的关键阶段：
- ScriptCopilot    压测脚本生成与校验
- BaselineCopilot  基线压测与测量
- DiagnosisCopilot 瓶颈归因
- TuningCopilot    参数寻优
- VerificationCopilot 结果验证
- ReportingCopilot  报告生成
"""

from __future__ import annotations

import json
from typing import Any, Callable

from ...common.exceptions import PerfTuneError
from ...common.stats import Comparator, ComparisonSettings
from ...common.types import (
    Attribution,
    Direction,
    EngineType,
    Measurement,
    Objective,
    TargetType,
)
from ...L1_execution.engines import get_engine
from ...L1_execution.measurement import (
    MeasurementPipeline,
    MeasurementPlan,
    MeasurementResult,
    compare_results,
    report_noise,
)
from ...L2_attribution.analyzers.attributor import (
    AttributionInput,
    Attributor,
    summarize_attributions,
)
from ...L2_attribution.collectors.db_metrics import get_collector
from ...L2_attribution.collectors.ebpf import EBPFCollector
from ...L2_attribution.collectors.system import SystemCollector, SystemSampler
from ...L3_optimizer.gate import CorrectnessGate
from ...L3_optimizer.tuner import Tuner, TunerConfig
from .base import Copilot, CopilotContext, CopilotResult


class ScriptCopilot(Copilot):
    """压测脚本 Copilot。

    负责把自然语言的压测需求转成结构化的 LoadTestSpec。
    """

    name = "script"
    stage = "script"
    capabilities = ("generate_script", "validate_script", "design_load_model")

    def __init__(self, llm=None, default_engine: EngineType = EngineType.SYSBENCH):
        self.llm = llm
        self.default_engine = default_engine

    def execute(self, context: CopilotContext) -> CopilotResult:
        spec_data = context.get("load_test_spec")
        if spec_data is None:
            if self.llm is None:
                return CopilotResult(
                    ok=False,
                    summary="未提供压测规格且未配置 LLM，无法生成脚本",
                    errors=["缺少 load_test_spec 或 LLM 客户端"],
                )
            spec_data = self._generate_with_llm(context)

        # 校验规格
        errors: list[str] = []
        warnings: list[str] = []
        if not spec_data.get("target"):
            errors.append("压测规格缺少 target")
        if spec_data.get("duration_sec", 0) < 10:
            warnings.append("压测时长过短，测量结果不可信（建议 >= 60s）")
        if not spec_data.get("warmup_sec"):
            warnings.append("未设置预热时间，首次运行可能受冷缓存影响")

        context.set("load_test_spec", spec_data)
        return CopilotResult(
            ok=not errors,
            summary=f"压测规格就绪：{spec_data.get('target')} / "
                    f"{spec_data.get('duration_sec')}s / {spec_data.get('threads')} 线程",
            data={"spec": spec_data},
            errors=errors,
            warnings=warnings,
            next_action="baseline",
        )

    def _generate_with_llm(self, context: CopilotContext) -> dict[str, Any]:
        prompt = f"""
根据以下信息生成压测规格，严格输出 JSON：
目标系统: {context.target.value}
描述: {context.workload_desc}
连接串: {context.config.get("dsn", "(未提供)")}

JSON 格式:
{{
  "engine": "sysbench|clickbench|k6|jmeter",
  "target": "压测目标",
  "duration_sec": 60,
  "warmup_sec": 10,
  "threads": 16,
  "data_scale": "800000",
  "table": "sbtest"
}}
"""
        try:
            raw = self.llm.complete(prompt)
        except Exception as exc:
            return {}
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}


class BaselineCopilot(Copilot):
    """基线测量 Copilot。

    负责建立可信的基线——这是整个闭环的参照点。
    """

    name = "baseline"
    stage = "baseline"
    capabilities = ("baseline", "measure")

    def __init__(self, plan: MeasurementPlan | None = None):
        self.plan = plan or MeasurementPlan()

    def execute(self, context: CopilotContext) -> CopilotResult:
        spec_data = context.get("load_test_spec")
        if not spec_data:
            return CopilotResult(
                ok=False, summary="缺少压测规格，无法建立基线",
                errors=["load_test_spec 未设置"], next_action="script",
            )

        engine_type = EngineType(spec_data.get("engine", "sysbench"))
        try:
            engine = get_engine(engine_type)
        except PerfTuneError as exc:
            return CopilotResult(ok=False, summary=f"引擎加载失败: {exc}", errors=[str(exc)])

        if not engine.is_available():
            return CopilotResult(
                ok=False,
                summary=f"压测引擎 {engine_type.value} 在本机不可用",
                errors=[f"{engine.binary} 不可用"],
                warnings=["可改用 custom 引擎接入自研压测脚本"],
                next_action="script",
            )

        from ...L1_execution.engines.base import LoadTestSpec

        spec = LoadTestSpec(
            engine=engine_type,
            target=spec_data.get("target", ""),
            duration_sec=int(spec_data.get("duration_sec", 60)),
            warmup_sec=int(spec_data.get("warmup_sec", 10)),
            threads=int(spec_data.get("threads", 16)),
            concurrency=int(spec_data.get("concurrency", spec_data.get("threads", 16))),
            extra_args=spec_data.get("extra_args", []),
            data_scale=spec_data.get("data_scale", ""),
            table=spec_data.get("table", ""),
        )

        pipeline = MeasurementPipeline(self.plan)
        sampler = SystemSampler(interval=1.0)
        sampler.start()
        result = pipeline.measure(engine, spec)
        sampler.stop()

        context.set("baseline_measurement_result", result)
        context.set("baseline_measurement", result.to_measurement())
        context.set("baseline_config", context.get("current_config", {}))
        context.set("system_snapshots", sampler.snapshots)
        context.set("noise_report", report_noise(result))

        if not result.reliable:
            return CopilotResult(
                ok=False, summary=f"基线测量不可信: {result.reason}",
                errors=[result.reason], next_action="script",
            )

        noise = context.get("noise_report", {})
        noisy = [m for m, info in noise.items() if info.get("relative_noise_pct", 0) > 15]
        warnings = []
        if noisy:
            warnings.append(
                f"以下指标噪声偏大（>{15}%），改进判定会趋保守: {', '.join(noisy)}"
            )

        summary = "；".join(
            f"{k}={v:.4g}" for k, v in list(result.aggregated.items())[:6]
        )
        return CopilotResult(
            ok=True,
            summary=f"基线建立完成（{len(result.runs)} 次运行）: {summary}",
            data={
                "aggregated": result.aggregated,
                "noise": result.noise,
                "outliers_dropped": result.outliers_dropped,
            },
            warnings=warnings,
            next_action="diagnose",
        )


class DiagnosisCopilot(Copilot):
    """瓶颈归因 Copilot。"""

    name = "diagnosis"
    stage = "diagnose"
    capabilities = ("diagnose", "attribute", "analyze_bottleneck")

    def __init__(self, attributor: Attributor | None = None):
        self.attributor = attributor or Attributor()

    def execute(self, context: CopilotContext) -> CopilotResult:
        data = AttributionInput(
            system_snapshots=context.get("system_snapshots", []),
            db_metrics=context.get("db_metrics", []),
            ebpf=context.get("ebpf_result"),
            execution_plans=context.get("execution_plans", []),
            slow_queries=context.get("slow_queries", []),
            target=context.target,
            objective_metrics=context.get("baseline_measurement_result").aggregated
            if context.get("baseline_measurement_result") else {},
        )

        # 采集 eBPF 内核画像
        if context.config.get("enable_ebpf", True):
            collector = EBPFCollector()
            capability = collector.capability()
            if capability["can_trace"]:
                ebpf_result = collector.collect()
                context.set("ebpf_result", ebpf_result)
                data.ebpf = ebpf_result

        attributions = self.attributor.analyze(data)
        context.set("attributions", attributions)

        if not attributions:
            return CopilotResult(
                ok=True,
                summary="未发现显著瓶颈——可进入参数寻优探索空间",
                data={"attributions": []},
                warnings=["归因结论为空，建议检查采集数据是否完整"],
                next_action="tune",
            )

        return CopilotResult(
            ok=True,
            summary=summarize_attributions(attributions),
            data={"attributions": [a.__dict__ for a in attributions]},
            next_action="tune",
        )


class TuningCopilot(Copilot):
    """参数寻优 Copilot。"""

    name = "tuning"
    stage = "tune"
    capabilities = ("tune", "optimize", "search_config")

    def __init__(self, knob_space=None, config: TunerConfig | None = None, llm=None):
        self.knob_space = knob_space
        self.config = config or TunerConfig()
        self.llm = llm

    def execute(self, context: CopilotContext) -> CopilotResult:
        baseline_measurement = context.get("baseline_measurement")
        if baseline_measurement is None:
            return CopilotResult(
                ok=False, summary="缺少基线测量，无法寻优",
                errors=["baseline_measurement 未设置"], next_action="baseline",
            )
        if self.knob_space is None:
            return CopilotResult(
                ok=False, summary="未配置旋钮空间", errors=["knob_space 未设置"],
            )

        baseline_config = context.get("baseline_config", {})
        attributions: list[Attribution] = context.get("attributions", [])

        # 只用高置信度的归因结论指导调优
        reliable = [a for a in attributions if a.confidence >= self.config.min_confidence]
        workload_signature = self._signature(reliable)

        tuner = Tuner(
            objective=context.objective,
            knob_space=self.knob_space,
            config=self.config,
            llm=self.llm,
            correctness_gate=CorrectnessGate(),
        )

        evaluator = context.get("evaluator")
        if evaluator is None:
            return CopilotResult(
                ok=False, summary="未提供评估回调", errors=["evaluator 未设置"],
            )

        result = tuner.tune(
            baseline_config=baseline_config,
            baseline_measurement=baseline_measurement,
            evaluator=evaluator,
            workload_signature=workload_signature,
            target_desc=context.target_desc,
        )

        context.set("tuner_result", result)
        context.set("best_config", result.best_config)

        if result.best is None:
            return CopilotResult(
                ok=False, summary="寻优未产出有效结果",
                errors=["没有找到优于基线的配置"],
            )

        improvement = 0.0
        primary = context.objective.metrics[0] if context.objective.metrics else None
        if primary:
            b = baseline_measurement.summary().get(primary, 0.0)
            c = result.best.summary().get(primary, 0.0)
            if b:
                direction = context.objective.direction_of(primary)
                improvement = ((c - b) / abs(b)) if direction == Direction.MAXIMIZE else ((b - c) / abs(b))

        return CopilotResult(
            ok=True,
            summary=f"寻优完成：{result.iterations} 轮迭代，主指标改进 {improvement:+.2%}",
            data={
                "best_config": result.best_config,
                "improvement": improvement,
                "iterations": result.iterations,
                "report": result.report,
            },
            next_action="verify",
        )

    @staticmethod
    def _signature(attributions: list[Attribution]) -> str:
        if not attributions:
            return ""
        parts = [f"{a.kind.value}: {a.summary}" for a in attributions[:3]]
        return " | ".join(parts)


class VerificationCopilot(Copilot):
    """结果验证 Copilot。

    负责独立复核调优结论——不信任上游的自我声明。
    """

    name = "verification"
    stage = "verify"
    capabilities = ("verify", "validate_result")

    def execute(self, context: CopilotContext) -> CopilotResult:
        result = context.get("tuner_result")
        if result is None:
            return CopilotResult(
                ok=False, summary="缺少寻优结果", errors=["tuner_result 未设置"],
                next_action="tune",
            )

        baseline = result.baseline
        best = result.best
        if baseline is None or best is None:
            return CopilotResult(ok=False, summary="基线或最优结果缺失", errors=["测量数据不完整"])

        comparator = Comparator(ComparisonSettings(
            alpha=0.05,
            min_relative_improvement=0.0,
            require_significance=False,
        ))
        comparison = comparator.compare(baseline, best, context.objective)

        errors: list[str] = []
        warnings: list[str] = []

        # 约束复核
        violated = context.objective.violated_constraints(best.summary())
        if violated:
            errors.append(f"最优配置违反约束: {', '.join(violated)}")

        # 噪声带复核
        if comparison.within_noise:
            warnings.append(
                "改进落在噪声带内——可能是测量漂移，建议增加重复次数后复测"
            )

        # 是否有门禁失败记录
        gate_failures = [
            r for r in getattr(result, "history", [])
            if r.measurement and not r.measurement.ok
        ]
        if gate_failures:
            warnings.append(f"{len(gate_failures)} 次评估失败")

        ok = not errors
        return CopilotResult(
            ok=ok,
            summary=(
                f"验证{'通过' if ok else '失败'}：{comparison.reason}"
            ),
            data={
                "comparison": comparison.__dict__,
                "violated_constraints": violated,
            },
            errors=errors,
            warnings=warnings,
            next_action="report" if ok else "tune",
        )


class ReportingCopilot(Copilot):
    """报告生成 Copilot。"""

    name = "reporting"
    stage = "report"
    capabilities = ("report", "summarize")

    def execute(self, context: CopilotContext) -> CopilotResult:
        result = context.get("tuner_result")
        if result is None:
            return CopilotResult(
                ok=False, summary="缺少寻优结果", errors=["tuner_result 未设置"],
                next_action="tune",
            )

        report = result.report
        context.set("report", report)

        # 汇总各阶段摘要
        sections: list[str] = []
        for key, label in (
            ("load_test_spec", "压测规格"),
            ("noise_report", "噪声基线"),
        ):
            value = context.get(key)
            if value:
                sections.append(f"{label}: {json.dumps(value, ensure_ascii=False, default=str)[:300]}")

        attributions = context.get("attributions", [])
        if attributions:
            sections.append(
                f"瓶颈归因: {', '.join(f'{a.kind.value}({a.confidence:.0%})' for a in attributions[:5])}"
            )

        return CopilotResult(
            ok=True,
            summary=f"报告已生成（{len(report)} 字符）",
            data={"report": report, "sections": sections},
            next_action="",
        )


def default_copilots(
    knob_space=None,
    plan: MeasurementPlan | None = None,
    tuner_config: TunerConfig | None = None,
    llm=None,
) -> list[Copilot]:
    """构造默认的 Copilot 集合，按生命周期顺序排列。"""
    return [
        ScriptCopilot(llm=llm),
        BaselineCopilot(plan=plan),
        DiagnosisCopilot(),
        TuningCopilot(knob_space=knob_space, config=tuner_config, llm=llm),
        VerificationCopilot(),
        ReportingCopilot(),
    ]
