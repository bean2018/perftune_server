"""L4 编排层测试：Pilot、Copilot、MCP 网关。"""

from __future__ import annotations

import json

import pytest

from perftune.common.types import Objective, TargetType
from perftune.L4_orchestration.gateway.mcp_gateway import PerfPilotGateway, ToolRegistry, ToolSpec
from perftune.L4_orchestration.pilot import ApprovalGate, Pilot
from perftune.L3_optimizer.space.knob_space import KnobSpace


class TestApprovalGate:
    def test_low_risk_auto_approved(self):
        gate = ApprovalGate(auto_approve_below="medium")
        req = gate.request("tune", "调整 buffer pool", risk_level="low")
        assert req.status == "approved"

    def test_high_risk_pending(self):
        gate = ApprovalGate(auto_approve_below="medium")
        req = gate.request("schema", "加索引", risk_level="high")
        assert req.status == "pending"
        assert not gate.check(req.action_id)

    def test_approve_then_check(self):
        gate = ApprovalGate(auto_approve_below="none")
        req = gate.request("tune", "改配置", risk_level="high")
        gate.approve(req.action_id, by="dba", comment="ok")
        assert gate.check(req.action_id) is True

    def test_reject(self):
        gate = ApprovalGate(auto_approve_below="none")
        req = gate.request("tune", "改配置", risk_level="high")
        gate.reject(req.action_id, by="dba", comment="太危险")
        assert gate.check(req.action_id) is False

    def test_approve_nonexistent_raises(self):
        from perftune.common.exceptions import OrchestrationError

        gate = ApprovalGate()
        with pytest.raises(OrchestrationError):
            gate.approve("nope")


class TestToolRegistry:
    def test_register_and_call(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            name="echo",
            description="回显",
            handler=lambda text="": {"echo": text},
        ))
        assert registry.call("echo", {"text": "hi"}) == {"echo": "hi"}

    def test_duplicate_registration_raises(self):
        from perftune.common.exceptions import OrchestrationError

        registry = ToolRegistry()
        registry.register(ToolSpec(name="x", description=""))
        with pytest.raises(OrchestrationError):
            registry.register(ToolSpec(name="x", description=""))

    def test_unknown_tool_raises(self):
        from perftune.common.exceptions import OrchestrationError

        registry = ToolRegistry()
        with pytest.raises(OrchestrationError):
            registry.get("missing")


class TestMCPGateway:
    def test_initialize_handshake(self):
        gateway = PerfPilotGateway()
        response = gateway.handle_mcp_request({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
        })
        assert response["result"]["serverInfo"]["name"] == "perftune-server"

    def test_tools_list(self):
        gateway = PerfPilotGateway()
        response = gateway.handle_mcp_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/list",
        })
        tools = response["result"]["tools"]
        assert len(tools) >= 5
        assert any(t["name"] == "compare_measurements" for t in tools)

    def test_tools_call(self):
        gateway = PerfPilotGateway()
        response = gateway.handle_mcp_request({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "compare_measurements",
                "arguments": {
                    "baseline": {"metrics": {"throughput": 100}, "samples": {"throughput": [100, 101, 99]}},
                    "candidate": {"metrics": {"throughput": 200}, "samples": {"throughput": [200, 201, 199]}},
                    "metrics": ["throughput"],
                },
            },
        })
        content = response["result"]["content"][0]["text"]
        payload = json.loads(content)
        assert payload["better"] is True

    def test_unknown_method_error(self):
        gateway = PerfPilotGateway()
        response = gateway.handle_mcp_request({
            "jsonrpc": "2.0", "id": 4, "method": "nonexistent",
        })
        assert "error" in response

    def test_audit_log_recorded(self):
        gateway = PerfPilotGateway()
        gateway.call_tool("list_capabilities", {})
        assert len(gateway.audit_log) == 1
        assert gateway.audit_log[0]["tool"] == "list_capabilities"

    def test_noise_band_tool(self):
        gateway = PerfPilotGateway()
        result = gateway.call_tool("estimate_noise_band", {"samples": [100, 102, 98, 101, 99, 103]})
        assert result["n"] == 6
        assert result["noise_band"] > 0

    def test_start_and_query_session(self):
        gateway = PerfPilotGateway()
        started = gateway.call_tool("start_session", {
            "target": "mysql",
            "metrics": ["throughput"],
            "constraints": {"p99_latency_ms": 50},
        })
        session_id = started["session_id"]
        status = gateway.call_tool("get_session_status", {"session_id": session_id})
        assert status["target"] == "mysql"
        assert status["objective"]["constraints"]["p99_latency_ms"] == 50

    def test_compare_detects_noise_only_change(self):
        gateway = PerfPilotGateway()
        result = gateway.call_tool("compare_measurements", {
            "baseline": {"metrics": {"throughput": 100}, "samples": {"throughput": [100, 102, 98, 101, 99, 103]}},
            "candidate": {"metrics": {"throughput": 101}, "samples": {"throughput": [101, 103, 99, 102, 100, 104]}},
            "metrics": ["throughput"],
        })
        assert result["better"] is False
        assert result["within_noise"] is True


class TestPilot:
    def test_run_with_fake_copilots(self, tmp_path):
        from perftune.L4_orchestration.copilots.base import Copilot, CopilotContext, CopilotResult

        class FakeCopilot(Copilot):
            name = "fake"
            stage = "script"
            capabilities = ("script",)

            def execute(self, context: CopilotContext) -> CopilotResult:
                context.set("fake_done", True)
                return CopilotResult(ok=True, summary="ok", next_action="")

        pilot = Pilot(
            copilots=[FakeCopilot()],
            state_dir=tmp_path / "sessions",
        )
        result = pilot.run(
            target=TargetType.MYSQL,
            objective=Objective(metrics=("throughput",)),
            stages=["script"],
        )
        assert result.ok is True
        assert len(result.steps) == 1
        assert result.steps[0].stage == "script"

    def test_failure_stops_pipeline(self, tmp_path):
        from perftune.L4_orchestration.copilots.base import Copilot, CopilotContext, CopilotResult

        class FailingCopilot(Copilot):
            name = "bad"
            stage = "script"
            capabilities = ("script",)

            def execute(self, context: CopilotContext) -> CopilotResult:
                return CopilotResult(ok=False, summary="failed", errors=["boom"])

        class SecondCopilot(Copilot):
            name = "second"
            stage = "baseline"
            capabilities = ("baseline",)

            def execute(self, context: CopilotContext) -> CopilotResult:
                return CopilotResult(ok=True, summary="should not run")

        pilot = Pilot(
            copilots=[FailingCopilot(), SecondCopilot()],
            state_dir=tmp_path / "sessions",
        )
        result = pilot.run(
            target=TargetType.MYSQL,
            objective=Objective(metrics=("throughput",)),
            stages=["script", "baseline"],
        )
        assert result.ok is False
        assert len(result.steps) == 1
        assert "boom" in result.error

    def test_session_persisted(self, tmp_path):
        from perftune.L4_orchestration.copilots.base import Copilot, CopilotContext, CopilotResult

        class NoopCopilot(Copilot):
            name = "noop"
            stage = "script"
            capabilities = ("script",)

            def execute(self, context: CopilotContext) -> CopilotResult:
                return CopilotResult(ok=True, summary="done")

        pilot = Pilot(copilots=[NoopCopilot()], state_dir=tmp_path / "sessions")
        pilot.run(
            target=TargetType.MYSQL,
            objective=Objective(metrics=("throughput",)),
            session_id="sess-test",
            stages=["script"],
        )
        assert "sess-test" in pilot.list_sessions()
        loaded = pilot.load_session("sess-test")
        assert loaded["result"]["ok"] is True
