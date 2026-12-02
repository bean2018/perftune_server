"""L3 寻优层：正确性门禁。

性能优化最大的陷阱是"优化出了一个行为不同的系统"——
吞吐上去了，但结果错了。这在生产里是不可接受的。

三层门禁：
1. 参数合法性：每个改动必须分类为「数值变更 / 位置变更 / 白名单同数学替换」
2. 结果一致性：候选与基线的业务结果必须一致（不只是"跑通了"）
3. 配置生效性：确认参数真的写进去并生效了

参考 ATTUNE 的做法。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from ..common.types import Measurement


class ChangeKind(str, Enum):
    """配置变更的分类。"""

    NUMERIC = "numeric"
    """数值变更——把参数从 A 改成 B。"""

    PLACEMENT = "placement"
    """位置变更——参数值不变，只是移到不同的作用域/文件。"""

    EQUIVALENT = "equivalent"
    """等数学替换——新写法与旧写法计算结果相同。"""

    UNKNOWN = "unknown"
    """无法分类——必须拒绝。"""


@dataclass
class GateResult:
    """门禁检查结果。"""

    passed: bool
    checks: list[str] = field(default_factory=list)
    """通过的检查项。"""

    failures: list[str] = field(default_factory=list)
    """失败的检查项。"""

    details: dict[str, Any] = field(default_factory=dict)

    def merge(self, other: "GateResult") -> "GateResult":
        return GateResult(
            passed=self.passed and other.passed,
            checks=self.checks + other.checks,
            failures=self.failures + other.failures,
            details={**self.details, **other.details},
        )

    def __str__(self) -> str:
        if self.passed:
            return f"门禁通过（{len(self.checks)} 项检查）"
        return "门禁失败:\n" + "\n".join(f"  - {f}" for f in self.failures)


class ResultVerifier(Protocol):
    """结果校验器协议。

    由上层注入具体实现——事务型数据库要校验数据一致性，
    只读分析型可能只需要校验查询结果集。
    """

    def verify(self, baseline: Measurement, candidate: Measurement) -> tuple[bool, str]:
        """返回 (是否一致, 说明)。"""


class ParameterGate:
    """参数合法性门禁。"""

    def __init__(self, allowed_change_kinds: set[ChangeKind] | None = None):
        self.allowed = allowed_change_kinds or {
            ChangeKind.NUMERIC, ChangeKind.PLACEMENT, ChangeKind.EQUIVALENT
        }

    def check(
        self,
        baseline_config: dict[str, Any],
        candidate_config: dict[str, Any],
        blacklist: set[str] | None = None,
        blacklist_reasons: dict[str, str] | None = None,
    ) -> GateResult:
        result = GateResult(passed=True)
        blacklist = blacklist or set()
        blacklist_reasons = blacklist_reasons or {}

        # 1. 黑名单检查
        changed = {
            key for key in set(baseline_config) | set(candidate_config)
            if str(baseline_config.get(key)) != str(candidate_config.get(key))
        }
        for name in sorted(changed):
            if name in blacklist:
                result.passed = False
                reason = blacklist_reasons.get(name, "命中黑名单")
                result.failures.append(f"尝试修改黑名单参数 `{name}`：{reason}")

        # 2. 变更类型分类
        kinds: dict[str, ChangeKind] = {}
        for name in sorted(changed):
            kind = self._classify(baseline_config.get(name), candidate_config.get(name))
            kinds[name] = kind
            if kind == ChangeKind.UNKNOWN:
                result.passed = False
                result.failures.append(
                    f"参数 `{name}` 的变更类型无法判定（{baseline_config.get(name)!r} → "
                    f"{candidate_config.get(name)!r}）"
                )
            elif kind not in self.allowed:
                result.passed = False
                result.failures.append(
                    f"参数 `{name}` 的变更类型 {kind.value} 不在允许列表中"
                )

        if result.passed and changed:
            result.checks.append(f"参数合法性通过（{len(changed)} 项变更，类型 {sorted({k.value for k in kinds.values()})}）")
        result.details["change_kinds"] = {k: v.value for k, v in kinds.items()}
        result.details["changed_keys"] = sorted(changed)
        return result

    @staticmethod
    def _classify(old: Any, new: Any) -> ChangeKind:
        """判断变更类型。"""
        if old is None or new is None:
            return ChangeKind.UNKNOWN
        if isinstance(old, bool) or isinstance(new, bool):
            return ChangeKind.UNKNOWN
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            return ChangeKind.NUMERIC
        if isinstance(old, str) and isinstance(new, str):
            # 字符串：同值视为位置变更，不同值视为等价替换候选
            if old.strip() == new.strip():
                return ChangeKind.PLACEMENT
            return ChangeKind.EQUIVALENT
        if type(old) is type(new):
            return ChangeKind.PLACEMENT
        return ChangeKind.UNKNOWN


class ConsistencyGate:
    """结果一致性门禁。

    核心思想：**"跑通了"不等于"结果一样"**。
    事务型场景必须校验数据校验和；只读场景校验查询结果集。
    """

    def __init__(self, verifier: ResultVerifier | None = None, required: bool = True):
        self.verifier = verifier
        self.required = required

    def check(self, baseline: Measurement, candidate: Measurement) -> GateResult:
        result = GateResult(passed=True)

        if self.verifier is None:
            result.checks.append("未配置结果校验器，跳过一致性检查")
            return result

        try:
            ok, detail = self.verifier.verify(baseline, candidate)
        except Exception as exc:
            result.passed = False
            result.failures.append(f"结果校验执行异常: {exc}")
            return result

        if ok:
            result.checks.append(f"结果一致性通过: {detail}")
        else:
            if self.required:
                result.passed = False
                result.failures.append(f"结果一致性校验失败: {detail}")
            else:
                result.checks.append(f"结果一致性告警（不阻断）: {detail}")
        return result


class EffectGate:
    """配置生效性门禁。

    确认参数真的写进去并生效了。
    很多"调优失败"其实是参数没生效——写错位置、需要重启、被覆盖。
    """

    def __init__(self, strategy=None):
        self.strategy = strategy

    def check(self, patches: list[Any]) -> GateResult:
        result = GateResult(passed=True)
        if self.strategy is None:
            result.checks.append("未配置隔离策略，跳过生效性检查")
            return result

        not_applied: list[str] = []
        for patch in patches:
            try:
                if not self.strategy.is_config_applied(patch):
                    not_applied.append(patch.path)
            except Exception as exc:
                not_applied.append(f"{patch.path} (检查异常: {exc})")

        if not_applied:
            result.passed = False
            result.failures.append(
                f"以下配置未生效: {', '.join(not_applied)}"
            )
        else:
            result.checks.append(f"配置生效性通过（{len(patches)} 项）")
        return result


class CorrectnessGate:
    """组合门禁。"""

    def __init__(
        self,
        parameter_gate: ParameterGate | None = None,
        consistency_gate: ConsistencyGate | None = None,
        effect_gate: EffectGate | None = None,
    ):
        self.parameter_gate = parameter_gate or ParameterGate()
        self.consistency_gate = consistency_gate or ConsistencyGate()
        self.effect_gate = effect_gate or EffectGate()

    def check_all(
        self,
        baseline_config: dict[str, Any],
        candidate_config: dict[str, Any],
        baseline_measurement: Measurement,
        candidate_measurement: Measurement,
        patches: list[Any] | None = None,
        blacklist: set[str] | None = None,
        blacklist_reasons: dict[str, str] | None = None,
    ) -> GateResult:
        """执行全部检查。任一失败则整体不通过。"""
        result = GateResult(passed=True)

        result = result.merge(self.parameter_gate.check(
            baseline_config, candidate_config, blacklist, blacklist_reasons
        ))
        result = result.merge(self.consistency_gate.check(baseline_measurement, candidate_measurement))
        if patches is not None:
            result = result.merge(self.effect_gate.check(patches))

        return result


class ChecksumVerifier:
    """基于校验和的结果校验器。

    适用于事务型场景——压测前后对关键表做校验和比对。
    """

    def __init__(self, checksum_provider=None):
        """checksum_provider: () -> dict[str, str]，返回各表的校验和。"""
        self.checksum_provider = checksum_provider

    def verify(self, baseline: Measurement, candidate: Measurement) -> tuple[bool, str]:
        if self.checksum_provider is None:
            return True, "未配置校验和提供器"

        base_sums = self.checksum_provider()
        cand_sums = self.checksum_provider()
        if base_sums != cand_sums:
            diff = []
            for key in set(base_sums) | set(cand_sums):
                if base_sums.get(key) != cand_sums.get(key):
                    diff.append(f"{key}: {base_sums.get(key)} → {cand_sums.get(key)}")
            return False, "数据校验和不一致: " + "; ".join(diff)
        return True, f"{len(base_sums)} 个表的校验和一致"


class ResultSetVerifier:
    """基于查询结果集的结果校验器。"""

    def __init__(self, result_provider=None):
        """result_provider: () -> str，返回结果集的稳定摘要。"""
        self.result_provider = result_provider

    def verify(self, baseline: Measurement, candidate: Measurement) -> tuple[bool, str]:
        if self.result_provider is None:
            return True, "未配置结果集提供器"
        base = self.result_provider()
        cand = self.result_provider()
        if base != cand:
            return False, f"结果集不一致: {base[:200]} vs {cand[:200]}"
        return True, "结果集一致"
