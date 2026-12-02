"""L4 编排层：MCP 统一网关。

复刻 PerfPilot-Hub 的核心设计：
**不要为每个工具单独接一个 MCP server，而是用一个网关统一暴露。**

这样做的收益：
- AI 客户端只需配置一个 MCP 端点
- 工具之间的编排逻辑可以放在网关侧，不必泄露给客户端
- 权限、审计、限流只需在一处实现
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ...common.exceptions import OrchestrationError
from ...common.types import Objective, TargetType


@dataclass
class ToolSpec:
    """工具规格（对应 MCP tool 定义）。"""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    handler: Callable[..., Any] | None = None
    category: str = "general"
    read_only: bool = True
    """只读工具不触发审批门禁。"""

    def to_mcp(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema or {"type": "object", "properties": {}},
        }


class ToolRegistry:
    """工具注册表。"""

    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise OrchestrationError(f"工具已注册: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        spec = self._tools.get(name)
        if spec is None:
            raise OrchestrationError(
                f"未知工具: {name}",
                detail=f"可用: {', '.join(sorted(self._tools))}",
            )
        return spec

    def list(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def mcp_tool_definitions(self) -> list[dict[str, Any]]:
        """输出 MCP tools/list 的标准格式。"""
        return [t.to_mcp() for t in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        spec = self.get(name)
        if spec.handler is None:
            raise OrchestrationError(f"工具未绑定处理器: {name}")
        return spec.handler(**(arguments or {}))


class PerfPilotGateway:
    """性能调优 MCP 网关。

    对外暴露一个 MCP 端点，内部挂载多个功能域的工具。
    """

    def __init__(self, pilot=None, knob_space=None):
        self.pilot = pilot
        self.knob_space = knob_space
        self.registry = ToolRegistry()
        self.audit_log: list[dict[str, Any]] = []
        self._sessions: dict[str, Any] = {}
        self._register_default_tools()

    # ---------- 工具注册 ----------

    def _register_default_tools(self) -> None:
        self.registry.register(ToolSpec(
            name="list_capabilities",
            description="列出性能调优工具链的全部能力与可用引擎",
            input_schema={"type": "object", "properties": {}},
            handler=self._tool_list_capabilities,
            category="meta",
        ))

        self.registry.register(ToolSpec(
            name="start_session",
            description="开启一次性能调优会话，设定目标系统与优化目标",
            input_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "目标系统类型：mysql/postgresql/clickhouse/..."},
                    "metrics": {"type": "array", "items": {"type": "string"}, "description": "优化指标列表"},
                    "constraints": {"type": "object", "description": "硬约束，如 {\"p99_latency_ms\": 50}"},
                    "target_desc": {"type": "string", "description": "目标系统描述"},
                    "workload_desc": {"type": "string", "description": "负载描述"},
                },
                "required": ["target"],
            },
            handler=self._tool_start_session,
            category="session",
        ))

        self.registry.register(ToolSpec(
            name="describe_knob_space",
            description="查看目标系统的可调参数空间、取值范围与黑名单",
            input_schema={
                "type": "object",
                "properties": {"target": {"type": "string"}},
            },
            handler=self._tool_describe_knob_space,
            category="tuning",
        ))

        self.registry.register(ToolSpec(
            name="reduce_search_space",
            description="用知识驱动方式缩减搜索空间，输出选中的旋钮与取值范围",
            input_schema={
                "type": "object",
                "properties": {
                    "max_knobs": {"type": "integer", "description": "保留的旋钮数量上限"},
                    "workload_signature": {"type": "string"},
                },
            },
            handler=self._tool_reduce_space,
            category="tuning",
        ))

        self.registry.register(ToolSpec(
            name="compare_measurements",
            description="比较两次测量结果，给出是否构成真实改进的判定（含噪声带与显著性）",
            input_schema={
                "type": "object",
                "properties": {
                    "baseline": {"type": "object", "description": "基线测量（含 samples）"},
                    "candidate": {"type": "object", "description": "候选测量（含 samples）"},
                    "metrics": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["baseline", "candidate"],
            },
            handler=self._tool_compare,
            category="measurement",
        ))

        self.registry.register(ToolSpec(
            name="estimate_noise_band",
            description="估计指定采样序列的噪声带，用于判断多大的差异才有意义",
            input_schema={
                "type": "object",
                "properties": {"samples": {"type": "array", "items": {"type": "number"}}},
                "required": ["samples"],
            },
            handler=self._tool_noise_band,
            category="measurement",
        ))

        self.registry.register(ToolSpec(
            name="get_session_status",
            description="查询会话当前状态、各阶段执行结果与产出",
            input_schema={
                "type": "object",
                "properties": {"session_id": {"type": "string"}},
                "required": ["session_id"],
            },
            handler=self._tool_session_status,
            category="session",
        ))

        self.registry.register(ToolSpec(
            name="list_sessions",
            description="列出所有历史调优会话",
            input_schema={"type": "object", "properties": {}},
            handler=self._tool_list_sessions,
            category="session",
        ))

    # ---------- 工具实现 ----------

    def _tool_list_capabilities(self) -> dict[str, Any]:
        from ...L1_execution.engines import available_engines

        return {
            "layers": {
                "L0_isolation": ["快照/还原", "配置变更", "回滚"],
                "L1_execution": ["sysbench", "clickbench", "benchbase", "k6", "jmeter", "custom"],
                "L2_attribution": ["系统指标", "DB内部指标", "eBPF内核透视", "执行计划分析"],
                "L3_optimizer": ["空间缩减", "BO/爬山搜索", "CEI约束优化", "正确性门禁"],
                "L4_orchestration": ["Pilot", "专家Copilot", "HITL审批", "MCP网关"],
            },
            "available_engines": available_engines(),
            "knob_space_loaded": self.knob_space is not None,
        }

    def _tool_start_session(
        self,
        target: str,
        metrics: list[str] | None = None,
        constraints: dict[str, float] | None = None,
        target_desc: str = "",
        workload_desc: str = "",
    ) -> dict[str, Any]:
        session_id = f"sess-{int(time.time())}"
        objective = Objective(
            metrics=tuple(metrics or ("throughput",)),
            constraints=constraints or {},
        )
        self._sessions[session_id] = {
            "target": target,
            "objective": objective,
            "target_desc": target_desc,
            "workload_desc": workload_desc,
            "created_at": time.time(),
            "status": "created",
        }
        return {
            "session_id": session_id,
            "target": target,
            "objective": {
                "metrics": list(objective.metrics),
                "constraints": objective.constraints,
            },
            "message": "会话已创建，可继续调用其它工具推进流程",
        }

    def _tool_describe_knob_space(self, target: str = "") -> dict[str, Any]:
        if self.knob_space is None:
            return {"error": "未加载旋钮空间"}
        return {
            "target": self.knob_space.target.value,
            "total_knobs": len(self.knob_space.knobs),
            "blacklisted": sorted(self.knob_space.blacklist),
            "groups": {g: len(names) for g, names in self.knob_space.groups.items()},
            "knobs": self.knob_space.to_prompt_context(limit=100),
        }

    def _tool_reduce_space(
        self, max_knobs: int = 20, workload_signature: str = ""
    ) -> dict[str, Any]:
        if self.knob_space is None:
            return {"error": "未加载旋钮空间"}
        from ...L3_optimizer.space.reducer import SpaceReducer

        reducer = SpaceReducer(max_knobs=max_knobs)
        result = reducer.reduce(self.knob_space, workload_signature=workload_signature)
        return {
            "selected_knobs": result.selected_knobs,
            "ranges": {k: list(v) for k, v in result.ranges.items()},
            "reasoning": result.reasoning,
            "reduction_ratio": result.reduction_ratio,
        }

    def _tool_compare(
        self,
        baseline: dict[str, Any],
        candidate: dict[str, Any],
        metrics: list[str] | None = None,
    ) -> dict[str, Any]:
        from ...common.stats import Comparator, ComparisonSettings
        from ...common.types import Measurement

        try:
            base_m = Measurement(
                run_id=baseline.get("run_id", "baseline"),
                engine=baseline.get("engine", "custom"),
                metrics=baseline.get("metrics", {}),
                samples=baseline.get("samples", {}),
            )
            cand_m = Measurement(
                run_id=candidate.get("run_id", "candidate"),
                engine=candidate.get("engine", "custom"),
                metrics=candidate.get("metrics", {}),
                samples=candidate.get("samples", {}),
            )
        except Exception as exc:
            return {"error": f"测量数据格式错误: {exc}"}

        objective = Objective(metrics=tuple(metrics or ("throughput",)))
        comparator = Comparator(ComparisonSettings())
        result = comparator.compare(base_m, cand_m, objective)
        return {
            "better": result.better,
            "within_noise": result.within_noise,
            "delta": result.delta,
            "improvement_ratio": result.improvement_ratio,
            "noise_band": result.noise_band,
            "p_value": result.p_value,
            "reason": result.reason,
        }

    def _tool_noise_band(self, samples: list[float]) -> dict[str, Any]:
        from ...common.stats import iqr_outliers, mad, noise_band, percentile

        if not samples:
            return {"error": "空采样序列"}
        kept, outliers = iqr_outliers(samples)
        return {
            "n": len(samples),
            "median": percentile(samples, 50),
            "p25": percentile(samples, 25),
            "p75": percentile(samples, 75),
            "mad": mad(samples),
            "noise_band": noise_band(samples),
            "outliers_removed": len(outliers),
            "kept_median": percentile(kept, 50),
        }

    def _tool_session_status(self, session_id: str) -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None:
            if self.pilot:
                try:
                    return self.pilot.load_session(session_id)
                except OrchestrationError:
                    pass
            return {"error": f"会话不存在: {session_id}"}
        return {
            "session_id": session_id,
            "target": session["target"],
            "status": session["status"],
            "objective": {
                "metrics": list(session["objective"].metrics),
                "constraints": session["objective"].constraints,
            },
            "created_at": session["created_at"],
        }

    def _tool_list_sessions(self) -> dict[str, Any]:
        if self.pilot:
            return {"sessions": self.pilot.list_sessions()}
        return {"sessions": list(self._sessions.keys())}

    # ---------- 网关调用 ----------

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """调用工具（带审计）。"""
        started = time.time()
        try:
            result = self.registry.call(name, arguments or {})
            ok = not (isinstance(result, dict) and result.get("error"))
            error = result.get("error", "") if isinstance(result, dict) else ""
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
            ok = False
            error = str(exc)

        self.audit_log.append({
            "tool": name,
            "arguments": arguments or {},
            "ok": ok,
            "error": error,
            "elapsed_sec": time.time() - started,
            "timestamp": time.time(),
        })
        return result if isinstance(result, dict) else {"result": result}

    def handle_mcp_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """处理 MCP JSON-RPC 请求。"""
        method = request.get("method")
        req_id = request.get("id")

        if method == "initialize":
            return self._rpc_response(req_id, {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "perftune-server", "version": "0.1.0"},
            })

        if method == "tools/list":
            return self._rpc_response(req_id, {"tools": self.registry.mcp_tool_definitions()})

        if method == "tools/call":
            params = request.get("params", {})
            name = params.get("name", "")
            arguments = params.get("arguments", {})
            result = self.call_tool(name, arguments)
            return self._rpc_response(req_id, {
                "content": [{
                    "type": "text",
                    "text": json.dumps(result, ensure_ascii=False, indent=2, default=str),
                }],
                "isError": bool(result.get("error")),
            })

        return self._rpc_error(req_id, -32601, f"未支持的方法: {method}")

    @staticmethod
    def _rpc_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
