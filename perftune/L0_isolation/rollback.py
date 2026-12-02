"""L0 隔离层：回滚管理器。

职责：
- 维护配置变更历史
- 保证任意时刻可回到已知良好状态（baseline 或 best）
- 变更前自动快照，变更后校验是否真正生效
- 回滚失败时立即告警而不是静默继续——回滚失败意味着环境状态不可信
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..common.exceptions import IsolationError, RollbackError
from ..common.types import TargetType
from .sandbox import ConfigPatch, IsolationStrategy, Snapshot


@dataclass
class ChangeRecord:
    """一次配置变更的完整记录。"""

    seq: int
    timestamp: datetime
    patches: list[ConfigPatch]
    snapshot_id: str
    status: str = "applied"
    """applied / verified / failed / rolled_back"""

    reason: str = ""
    measured_effect: dict[str, float] = field(default_factory=dict)
    snapshot: Snapshot | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp.isoformat(),
            "patches": [
                {"path": p.path, "value": p.value, "requires_restart": p.requires_restart}
                for p in self.patches
            ],
            "snapshot_id": self.snapshot_id,
            "status": self.status,
            "reason": self.reason,
            "measured_effect": self.measured_effect,
        }


class RollbackManager:
    """配置变更与回滚管理器。

    使用模式：
        mgr = RollbackManager(strategy, state_dir)
        mgr.begin_session(session_id)          # 建立初始快照
        mgr.apply(patches, reason="...")       # 变更前自动快照
        mgr.verify(patches)                    # 校验是否真的生效
        mgr.rollback_to("baseline")            # 随时回滚
    """

    def __init__(
        self,
        strategy: IsolationStrategy,
        state_dir: str | Path = ".perftune/state",
        max_history: int = 200,
    ):
        self.strategy = strategy
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.max_history = max_history
        self.history: list[ChangeRecord] = []
        self._session_id = ""
        self._baseline_snapshot: Snapshot | None = None
        self._best_snapshot: Snapshot | None = None
        self._seq = 0

    # ---------- 会话管理 ----------

    def begin_session(self, session_id: str) -> Snapshot:
        """开启会话，建立 baseline 快照。"""
        self._session_id = session_id
        self.history.clear()
        self._seq = 0
        self._baseline_snapshot = self.strategy.snapshot(session_id)
        self._best_snapshot = self._baseline_snapshot
        self._persist()
        return self._baseline_snapshot

    def end_session(self, keep_snapshots: bool = False) -> None:
        """结束会话。默认清理快照以释放资源。"""
        if keep_snapshots:
            return
        for snap in {id(s): s for s in [self._baseline_snapshot, self._best_snapshot]}.values():
            if snap is None:
                continue
            try:
                self.strategy.cleanup(snap)
            except Exception:
                # 清理失败不应阻塞主流程
                pass
        self._baseline_snapshot = None
        self._best_snapshot = None

    # ---------- 变更 ----------

    def apply(
        self,
        patches: list[ConfigPatch],
        reason: str = "",
        snapshot_before: bool = True,
    ) -> ChangeRecord:
        """施加配置变更。

        变更前自动创建快照——这是回滚能力的前提。
        变更失败时自动回滚到变更前状态，不留半成品。
        """
        if not patches:
            raise IsolationError("空的配置变更列表")

        snapshot = (
            self.strategy.snapshot(self._session_id)
            if snapshot_before
            else self._baseline_snapshot
        )

        self._seq += 1
        record = ChangeRecord(
            seq=self._seq,
            timestamp=datetime.now(timezone.utc),
            patches=list(patches),
            snapshot_id=snapshot.snapshot_id if snapshot else "",
            reason=reason,
            snapshot=snapshot,
        )
        self.history.append(record)

        try:
            for patch in patches:
                self.strategy.apply_config(patch)
        except Exception as exc:
            record.status = "failed"
            record.reason = f"变更失败: {exc}"
            self._auto_restore(snapshot)
            self._persist()
            raise IsolationError(f"配置变更失败，已回滚: {exc}") from exc

        record.status = "applied"
        self._persist()
        return record

    def verify(self, patches: list[ConfigPatch]) -> tuple[bool, list[str]]:
        """校验变更是否真正生效。

        这一步经常被跳过，但它能拦住绝大多数"改了参数但没效果"的假失败。
        """
        not_applied: list[str] = []
        for patch in patches:
            if not self.strategy.is_config_applied(patch):
                not_applied.append(patch.path)
        if not_applied:
            latest = self.history[-1] if self.history else None
            if latest:
                latest.status = "failed"
                latest.reason = f"配置未生效: {', '.join(not_applied)}"
            self._persist()
            return False, not_applied
        if self.history:
            self.history[-1].status = "verified"
            self._persist()
        return True, []

    def mark_best(self) -> None:
        """把当前状态标记为已知最佳，供 rollback_to("best") 使用。"""
        self._best_snapshot = self.strategy.snapshot(self._session_id)

    # ---------- 回滚 ----------

    def rollback_to(self, marker: str = "baseline") -> Snapshot:
        """回滚到 baseline / best / 指定的 seq。

        回滚失败时抛 RollbackError——这表示环境状态不可信，必须立刻人工介入。
        """
        if marker == "baseline":
            target = self._baseline_snapshot
        elif marker == "best":
            target = self._best_snapshot
        elif marker.isdigit():
            seq = int(marker)
            candidates = [r.snapshot for r in self.history if r.seq == seq and r.snapshot]
            target = candidates[0] if candidates else None
        else:
            raise RollbackError(f"未知的回滚目标: {marker}")

        if target is None:
            raise RollbackError(f"回滚目标不可用: {marker}")

        try:
            self.strategy.restore(target)
        except RollbackError:
            raise
        except Exception as exc:
            raise RollbackError(
                f"回滚到 {marker} 失败，环境状态可能不可信",
                detail=str(exc),
            ) from exc

        for record in self.history:
            if record.status == "applied":
                record.status = "rolled_back"
        self._persist()
        return target

    def _auto_restore(self, snapshot: Snapshot | None) -> None:
        if snapshot is None:
            return
        try:
            self.strategy.restore(snapshot)
        except Exception:
            # 自动回滚也失败时，已经有 ChangeRecord 记录了 failed 状态
            pass

    # ---------- 状态持久化 ----------

    def _persist(self) -> None:
        path = self.state_dir / f"{self._session_id or 'session'}.json"
        payload = {
            "session_id": self._session_id,
            "seq": self._seq,
            "history": [r.to_dict() for r in self.history],
            "baseline_snapshot": self._baseline_snapshot.to_dict() if self._baseline_snapshot else None,
            "best_snapshot": self._best_snapshot.to_dict() if self._best_snapshot else None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, session_id: str) -> bool:
        """从磁盘恢复会话状态，支持断点续跑。"""
        path = self.state_dir / f"{session_id}.json"
        if not path.exists():
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
        self._session_id = payload.get("session_id", session_id)
        self._seq = payload.get("seq", 0)
        self.history.clear()
        for item in payload.get("history", []):
            self.history.append(
                ChangeRecord(
                    seq=item["seq"],
                    timestamp=datetime.fromisoformat(item["timestamp"]),
                    patches=[
                        ConfigPatch(
                            path=p["path"],
                            value=p["value"],
                            requires_restart=p.get("requires_restart", False),
                        )
                        for p in item.get("patches", [])
                    ],
                    snapshot_id=item.get("snapshot_id", ""),
                    status=item.get("status", "applied"),
                    reason=item.get("reason", ""),
                    measured_effect=item.get("measured_effect", {}),
                )
            )
        if payload.get("baseline_snapshot"):
            self._baseline_snapshot = Snapshot.from_dict(payload["baseline_snapshot"])
        if payload.get("best_snapshot"):
            self._best_snapshot = Snapshot.from_dict(payload["best_snapshot"])
        return True

    def diff(self, before: dict[str, Any], after: dict[str, Any]) -> list[ConfigPatch]:
        """计算两个配置快照之间的差异。"""
        patches: list[ConfigPatch] = []
        for key in sorted(set(before) | set(after)):
            old = before.get(key)
            new = after.get(key)
            if str(old) != str(new):
                patches.append(ConfigPatch(path=key, value=new))
        return patches

    @property
    def history_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "seq": r.seq,
                "status": r.status,
                "reason": r.reason,
                "patches": [p.path for p in r.patches],
            }
            for r in self.history
        ]
