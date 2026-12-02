"""L4 编排层：Pilot 编排器。

复刻 PerfPilot-Hub 的 Pilot + Copilot 模式：
- 理解用户意图
- 制定计划（阶段序列）
- 委派给专业 Copilot
- 协调进度
- 保持人类掌控（HITL 门禁）

关键设计：
1. **状态机驱动**——每个阶段有明确的输入输出契约，可断点恢复
2. **HITL 门禁**——高风险动作（改配置、建索引、动 schema）必须人工确认
3. **不吞错**——失败要明确暴露，而不是静默跳过
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..common.exceptions import HumanApprovalRequired, OrchestrationError
from ..common.types import Objective, TargetType
from .copilots.base import Copilot, CopilotContext, CopilotResult
from .copilots.specialists import default_copilots


@dataclass
class ApprovalRequest:
    """人工审批请求。"""

    action_id: str
    action_type: str
    description: str
    details: dict[str, Any] = field(default_factory=dict)
    risk_level: str = "medium"
    """low / medium / high。"""

    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "pending"
    """pending / approved / rejected。"""

    decided_at: datetime | None = None
    decided_by: str = ""
    comment: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "description": self.description,
            "details": self.details,
            "risk_level": self.risk_level,
            "created_at": self.created_at.isoformat(),
            "status": self.status,
            "decided_at": self.decided_at.isoformat() if self.decided_at else None,
            "decided_by": self.decided_by,
            "comment": self.comment,
        }


class ApprovalGate:
    """人工审批门禁。

    高风险操作（改配置、建索引、动 schema、重启生产实例）必须先获批准。
    """

    def __init__(self, auto_approve_below: str = "medium"):
        """auto_approve_below: 低于该风险级别自动批准（low / medium / high / none）。"""
        self.auto_approve_below = auto_approve_below
        self.pending: dict[str, ApprovalRequest] = {}
        self.history: list[ApprovalRequest] = []
        self._order = {"low": 0, "medium": 1, "high": 2}

    def request(self, action_type: str, description: str, details: dict[str, Any] | None = None,
                risk_level: str = "medium") -> ApprovalRequest:
        """请求审批。低风险自动通过。"""
        action_id = f"act-{int(time.time() * 1000)}"
        req = ApprovalRequest(
            action_id=action_id,
            action_type=action_type,
            description=description,
            details=details or {},
            risk_level=risk_level,
        )

        if self._order.get(risk_level, 1) <= self._order.get(self.auto_approve_below, 1) \
                and self.auto_approve_below != "none":
            req.status = "approved"
            req.decided_at = datetime.now(timezone.utc)
            req.decided_by = "auto"
        else:
            req.status = "pending"

        self.pending[action_id] = req
        self.history.append(req)
        return req

    def approve(self, action_id: str, by: str = "operator", comment: str = "") -> ApprovalRequest:
        req = self.pending.get(action_id)
        if req is None:
            raise OrchestrationError(f"审批请求不存在: {action_id}")
        req.status = "approved"
        req.decided_at = datetime.now(timezone.utc)
        req.decided_by = by
        req.comment = comment
        return req

    def reject(self, action_id: str, by: str = "operator", comment: str = "") -> ApprovalRequest:
        req = self.pending.get(action_id)
        if req is None:
            raise OrchestrationError(f"审批请求不存在: {action_id}")
        req.status = "rejected"
        req.decided_at = datetime.now(timezone.utc)
        req.decided_by = by
        req.comment = comment
        return req

    def check(self, action_id: str) -> bool:
        req = self.pending.get(action_id)
        return req is not None and req.status == "approved"


@dataclass
class StepResult:
    """一个阶段的执行结果。"""

    stage: str
    copilot: str
    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "copilot": self.copilot,
            "ok": self.ok,
            "summary": self.summary,
            "data": self.data,
            "errors": self.errors,
            "warnings": self.warnings,
            "elapsed_sec": self.elapsed_sec,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class OrchestrationResult:
    """编排结果。"""

    session_id: str
    ok: bool
    steps: list[StepResult] = field(default_factory=list)
    report: str = ""
    final_config: dict[str, Any] = field(default_factory=dict)
    pending_approvals: list[ApprovalRequest] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "ok": self.ok,
            "steps": [s.to_dict() for s in self.steps],
            "report": self.report,
            "final_config": self.final_config,
            "pending_approvals": [a.to_dict() for a in self.pending_approvals],
            "error": self.error,
        }


class Pilot:
    """Pilot 编排器。

    用法：
        pilot = Pilot(knob_space=space, llm=client)
        result = pilot.run(
            target=TargetType.MYSQL,
            objective=Objective(metrics=("throughput",)),
            evaluator=my_evaluator,
        )
    """

    def __init__(
        self,
        copilots: list[Copilot] | None = None,
        knob_space=None,
        llm=None,
        approval_gate: ApprovalGate | None = None,
        state_dir: str | Path = ".perftune/sessions",
        plan=None,
        tuner_config=None,
    ):
        self.copilots = copilots or default_copilots(
            knob_space=knob_space, plan=plan, tuner_config=tuner_config, llm=llm
        )
        self.llm = llm
        self.approval_gate = approval_gate or ApprovalGate()
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._registry = {c.stage: c for c in self.copilots}

    # ---------- 编排 ----------

    def run(
        self,
        target: TargetType,
        objective: Objective,
        session_id: str | None = None,
        target_desc: str = "",
        workload_desc: str = "",
        config: dict[str, Any] | None = None,
        evaluator: Callable[[dict[str, Any]], Any] | None = None,
        stages: list[str] | None = None,
        stop_on_error: bool = True,
    ) -> OrchestrationResult:
        """执行完整的调优流程。"""
        session_id = session_id or f"sess-{int(time.time())}"
        context = CopilotContext(
            session_id=session_id,
            target=target,
            objective=objective,
            target_desc=target_desc,
            workload_desc=workload_desc,
            config=config or {},
        )
        if evaluator is not None:
            context.set("evaluator", evaluator)

        pipeline = stages or ["script", "baseline", "diagnose", "tune", "verify", "report"]
        result = OrchestrationResult(session_id=session_id, ok=True)

        for stage in pipeline:
            copilot = self._registry.get(stage)
            if copilot is None:
                result.ok = False
                result.error = f"未注册的阶段: {stage}"
                break

            started = time.time()
            try:
                step_result = copilot.execute(context)
            except HumanApprovalRequired as exc:
                result.ok = False
                result.error = str(exc)
                break
            except Exception as exc:
                step_result = CopilotResult(
                    ok=False,
                    summary=f"阶段 {stage} 执行异常",
                    errors=[f"{type(exc).__name__}: {exc}"],
                )

            step = StepResult(
                stage=stage,
                copilot=copilot.name,
                ok=step_result.ok,
                summary=step_result.summary,
                data=step_result.data,
                errors=step_result.errors,
                warnings=step_result.warnings,
                elapsed_sec=time.time() - started,
            )
            result.steps.append(step)
            self._persist(session_id, result, context)

            if not step_result.ok:
                result.ok = False
                if not step_result.errors:
                    result.error = f"阶段 {stage} 未通过"
                else:
                    result.error = "; ".join(step_result.errors)
                if stop_on_error:
                    break
                continue

            # 处理审批请求
            if step_result.next_action == "" and stage == "report":
                pass

        # 汇总
        result.report = context.get("report", "")
        result.final_config = context.get("best_config", {})
        result.pending_approvals = [
            r for r in self.approval_gate.pending.values() if r.status == "pending"
        ]
        self._persist(session_id, result, context)
        return result

    def run_stage(
        self,
        stage: str,
        context: CopilotContext,
    ) -> StepResult:
        """单独执行一个阶段（用于交互式推进）。"""
        copilot = self._registry.get(stage)
        if copilot is None:
            raise OrchestrationError(f"未注册的阶段: {stage}")
        started = time.time()
        result = copilot.execute(context)
        return StepResult(
            stage=stage,
            copilot=copilot.name,
            ok=result.ok,
            summary=result.summary,
            data=result.data,
            errors=result.errors,
            warnings=result.warnings,
            elapsed_sec=time.time() - started,
        )

    # ---------- 意图路由 ----------

    def route(self, intent: str) -> Copilot | None:
        """根据意图选择 Copilot。"""
        for copilot in self.copilots:
            if copilot.can_handle(intent):
                return copilot
        return None

    def describe_copilots(self) -> list[dict[str, Any]]:
        return [c.describe() for c in self.copilots]

    # ---------- 持久化 ----------

    def _persist(
        self, session_id: str, result: OrchestrationResult, context: CopilotContext
    ) -> None:
        path = self.state_dir / f"{session_id}.json"
        payload = {
            "result": result.to_dict(),
            "artifacts": {
                k: (v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else str(v))
                for k, v in context.artifacts.items()
                if k not in {"evaluator"}
            },
            "notes": context.notes,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def load_session(self, session_id: str) -> dict[str, Any]:
        path = self.state_dir / f"{session_id}.json"
        if not path.exists():
            raise OrchestrationError(f"会话不存在: {session_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_sessions(self) -> list[str]:
        return sorted(p.stem for p in self.state_dir.glob("*.json"))
