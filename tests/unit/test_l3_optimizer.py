"""L3 寻优层测试：空间缩减、约束优化、正确性门禁。"""

from __future__ import annotations

import pytest

from perftune.common.types import Direction, Knob, Measurement, Objective, TargetType
from perftune.L3_optimizer.gate import (
    ChangeKind,
    ChecksumVerifier,
    ConsistencyGate,
    CorrectnessGate,
    ParameterGate,
)
from perftune.L3_optimizer.search.constrained import (
    ConstrainedObjective,
    constrained_expected_improvement,
)
from perftune.L3_optimizer.space.knob_space import KnobSpace, apply_default_blacklist
from perftune.L3_optimizer.space.reducer import SpaceReducer


def build_space() -> KnobSpace:
    space = KnobSpace(target=TargetType.MYSQL)
    for i in range(40):
        space.add(Knob(
            name=f"knob_{i}",
            value=100,
            min_value=10,
            max_value=1000,
            group=f"group_{i % 5}",
            description=f"测试旋钮 {i}",
        ))
    space.add(Knob(
        name="innodb_flush_log_at_trx_commit",
        value=1, min_value=0, max_value=2,
        group="durability", risky=True,
    ))
    return space


class TestKnobSpace:
    def test_blacklist_removes_from_available(self):
        space = apply_default_blacklist(build_space())
        assert space.is_blacklisted("innodb_flush_log_at_trx_commit")
        names = [k.name for k in space.available()]
        assert "innodb_flush_log_at_trx_commit" not in names

    def test_group_filtering(self):
        space = build_space()
        group_knobs = space.available("group_0")
        assert len(group_knobs) == 8
        assert all(k.group == "group_0" for k in group_knobs)

    def test_roundtrip_serialization(self):
        space = build_space()
        restored = KnobSpace.from_dict(space.to_dict())
        assert len(restored.knobs) == len(space.knobs)
        assert restored.target == space.target

    def test_knob_clamp(self):
        knob = Knob(name="x", value=100, min_value=10, max_value=1000)
        assert knob.clamp(5) == 10
        assert knob.clamp(5000) == 1000
        assert knob.clamp(500) == 500


class TestSpaceReducer:
    def test_reduces_to_max_knobs(self):
        space = build_space()
        reducer = SpaceReducer(max_knobs=15)
        result = reducer.reduce(space)
        assert len(result.selected_knobs) == 15
        # 41 个旋钮中 1 个进了黑名单，候选池为 40
        assert result.total_count == 40
        assert result.dropped_count == 25
        assert result.reduction_ratio > 0.6

    def test_blacklist_never_selected(self):
        space = apply_default_blacklist(build_space())
        reducer = SpaceReducer(max_knobs=10)
        result = reducer.reduce(space)
        assert "innodb_flush_log_at_trx_commit" not in result.selected_knobs

    def test_group_diversity_preserved(self):
        """避免所有旋钮都来自同一组，保证搜索空间多样性。"""
        space = build_space()
        reducer = SpaceReducer(max_knobs=15)
        result = reducer.reduce(space)
        groups = {space.get(n).group for n in result.selected_knobs}
        assert len(groups) >= 4

    def test_ranges_shrunk(self):
        space = build_space()
        reducer = SpaceReducer(max_knobs=5, shrink_ratio=0.5)
        result = reducer.reduce(space)
        for name, (lo, hi) in result.ranges.items():
            assert lo > 10 or hi < 1000
            assert lo < hi


class TestConstrainedObjective:
    def setup_method(self):
        self.objective = Objective(
            metrics=("throughput",),
            directions=(Direction.MAXIMIZE,),
            constraints={"p99_latency_ms": 50.0},
        )
        self.scored = ConstrainedObjective(self.objective)

    def test_feasible_passes(self):
        info = self.scored.check({"throughput": 100, "p99_latency_ms": 30})
        assert info.is_feasible()

    def test_infeasible_detected(self):
        info = self.scored.check({"throughput": 100, "p99_latency_ms": 80})
        assert not info.is_feasible()
        assert "p99_latency_ms" in info.violated

    def test_infeasible_scores_much_lower(self):
        feasible = self.scored.score({"throughput": 100, "p99_latency_ms": 30})
        infeasible = self.scored.score({"throughput": 1000, "p99_latency_ms": 80})
        assert infeasible < feasible

    def test_cei_zero_for_infeasible(self):
        from perftune.L3_optimizer.search.constrained import ConstraintInfo

        info = ConstraintInfo(violated=["p99"], violation_magnitude=0.5)
        assert constrained_expected_improvement(100, 1000, info) == 0.0

    def test_cei_positive_for_feasible_improvement(self):
        from perftune.L3_optimizer.search.constrained import ConstraintInfo

        info = ConstraintInfo(violated=[], violation_magnitude=0.0)
        assert constrained_expected_improvement(100, 200, info) > 0

    def test_cei_zero_for_no_improvement(self):
        from perftune.L3_optimizer.search.constrained import ConstraintInfo

        info = ConstraintInfo(violated=[], violation_magnitude=0.0)
        assert constrained_expected_improvement(100, 100, info) == 0.0


class TestParameterGate:
    def test_numeric_change_allowed(self):
        gate = ParameterGate()
        result = gate.check({"a": 1}, {"a": 2})
        assert result.passed is True
        assert result.details["change_kinds"]["a"] == ChangeKind.NUMERIC.value

    def test_blacklist_change_blocked(self):
        gate = ParameterGate()
        result = gate.check(
            {"innodb_flush_log_at_trx_commit": "1"},
            {"innodb_flush_log_at_trx_commit": "2"},
            blacklist={"innodb_flush_log_at_trx_commit"},
            blacklist_reasons={"innodb_flush_log_at_trx_commit": "会丢数据"},
        )
        assert result.passed is False
        assert any("黑名单" in f for f in result.failures)

    def test_type_change_rejected(self):
        gate = ParameterGate()
        result = gate.check({"a": 1}, {"a": "abc"})
        assert result.passed is False

    def test_bool_change_rejected(self):
        gate = ParameterGate()
        result = gate.check({"a": False}, {"a": True})
        assert result.passed is False

    def test_no_change_passes(self):
        gate = ParameterGate()
        result = gate.check({"a": 1}, {"a": 1})
        assert result.passed is True


class TestCorrectnessGate:
    def test_all_gates_must_pass(self):
        gate = CorrectnessGate()
        baseline = Measurement(run_id="b", engine="sysbench",
                               metrics={"throughput": 100}, samples={"throughput": [100, 101, 99]})
        candidate = Measurement(run_id="c", engine="sysbench",
                                metrics={"throughput": 200}, samples={"throughput": [200, 201, 199]})
        result = gate.check_all(
            {"a": 1}, {"a": 2}, baseline, candidate, patches=None,
            blacklist=set(),
        )
        assert result.passed is True

    def test_inconsistent_results_block(self):
        gate = CorrectnessGate(consistency_gate=ConsistencyGate(verifier=None))
        baseline = Measurement(run_id="b", engine="sysbench", metrics={}, samples={})
        candidate = Measurement(run_id="c", engine="sysbench", metrics={}, samples={})

        class BadVerifier:
            def verify(self, b, c):
                return False, "校验和不匹配"

        gate.consistency_gate.verifier = BadVerifier()
        result = gate.check_all({}, {"a": 2}, baseline, candidate)
        assert result.passed is False

    def test_checksum_verifier_detects_difference(self):
        """校验和必须在两次读取之间变化时才能检测到差异。"""
        state = {"t1": "aaa"}
        call_count = {"n": 0}

        def provider():
            call_count["n"] += 1
            # 第一次调用返回 aaa，第二次返回 bbb
            return {"t1": "aaa" if call_count["n"] == 1 else "bbb"}

        verifier = ChecksumVerifier(checksum_provider=provider)
        baseline = Measurement(run_id="b", engine="sysbench")
        candidate = Measurement(run_id="c", engine="sysbench")
        ok, detail = verifier.verify(baseline, candidate)
        assert ok is False
        assert "不一致" in detail

    def test_checksum_verifier_passes_when_identical(self):
        verifier = ChecksumVerifier(checksum_provider=lambda: {"t1": "same"})
        baseline = Measurement(run_id="b", engine="sysbench")
        candidate = Measurement(run_id="c", engine="sysbench")
        ok, detail = verifier.verify(baseline, candidate)
        assert ok is True
        assert "一致" in detail
