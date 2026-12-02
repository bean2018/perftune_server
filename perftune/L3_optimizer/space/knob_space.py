"""L3 寻优层：旋钮空间定义。

对应 OtterTune 的 Knob Identification 组件：
- DBMS 有数百个旋钮，但只有一小部分影响性能
- 需要给旋钮排重要性顺序，并增量式扩展旋钮数量

本模块负责：
1. 旋钮元数据管理（范围、风险标记、分组）
2. **黑名单机制**——这是安全底线，防止调优出丢数据或行为改变的系统
3. 旋钮到配置路径的映射
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ...common.exceptions import ConfigError
from ...common.types import Knob, TargetType


@dataclass
class KnobSpace:
    """旋钮空间。"""

    target: TargetType
    knobs: dict[str, Knob] = field(default_factory=dict)
    blacklist: set[str] = field(default_factory=set)
    """禁调旋钮。原因见 blacklist_reasons。"""

    blacklist_reasons: dict[str, str] = field(default_factory=dict)
    groups: dict[str, list[str]] = field(default_factory=dict)

    def add(self, knob: Knob) -> None:
        self.knobs[knob.name] = knob
        self.groups.setdefault(knob.group, []).append(knob.name)

    def get(self, name: str) -> Knob | None:
        return self.knobs.get(name)

    def is_blacklisted(self, name: str) -> bool:
        return name in self.blacklist

    def blacklist_knob(self, name: str, reason: str) -> None:
        """把旋钮加入黑名单。"""
        self.blacklist.add(name)
        self.blacklist_reasons[name] = reason

    def available(self, group: str | None = None) -> list[Knob]:
        """返回可调用的旋钮（已排除黑名单）。"""
        pool = (
            [self.knobs[n] for n in self.groups.get(group, [])]
            if group
            else list(self.knobs.values())
        )
        return [k for k in pool if k.name not in self.blacklist]

    def by_risk(self) -> list[Knob]:
        """按风险分组返回——高风险旋钮需要额外审批。"""
        return sorted(self.knobs.values(), key=lambda k: (not k.risky, k.group, k.name))

    def to_prompt_context(self, limit: int = 200) -> str:
        """生成给 LLM 用的旋钮清单。"""
        lines: list[str] = []
        for knob in sorted(self.knobs.values(), key=lambda k: (k.group, k.name)):
            if knob.name in self.blacklist:
                continue
            if len(lines) >= limit:
                break
            rng = ""
            if knob.min_value is not None and knob.max_value is not None:
                rng = f"[{knob.min_value}, {knob.max_value}]"
            unit = f" {knob.unit}" if knob.unit else ""
            dynamic = "" if knob.dynamic else " (需重启)"
            risk = " ⚠️高风险" if knob.risky else ""
            desc = f" - {knob.description}" if knob.description else ""
            lines.append(
                f"- {knob.name}{rng}{unit}{dynamic}{risk}: 当前={knob.value}{desc}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.value,
            "knobs": {
                name: {
                    "value": k.value,
                    "min": k.min_value,
                    "max": k.max_value,
                    "unit": k.unit,
                    "description": k.description,
                    "dynamic": k.dynamic,
                    "group": k.group,
                    "risky": k.risky,
                    "source": k.source,
                }
                for name, k in self.knobs.items()
            },
            "blacklist": sorted(self.blacklist),
            "blacklist_reasons": self.blacklist_reasons,
            "groups": self.groups,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnobSpace":
        space = cls(target=TargetType(data["target"]))
        for name, spec in data.get("knobs", {}).items():
            space.add(Knob(
                name=name,
                value=spec.get("value"),
                min_value=spec.get("min"),
                max_value=spec.get("max"),
                unit=spec.get("unit", ""),
                description=spec.get("description", ""),
                dynamic=spec.get("dynamic", True),
                group=spec.get("group", "general"),
                source=spec.get("source", "manual"),
                risky=spec.get("risky", False),
            ))
        space.blacklist = set(data.get("blacklist", []))
        space.blacklist_reasons = data.get("blacklist_reasons", {})
        space.groups = data.get("groups", {})
        return space

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "KnobSpace":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------- 内置黑名单 ----------

# 这些旋钮即使能提性能也绝不能调：会改变持久性语义、导致数据丢失、
# 或让"性能对比"失去意义（因为基线和候选跑的是不同的行为）。
DEFAULT_BLACKLIST: dict[str, str] = {
    # --- 持久性与数据安全 ---
    "innodb_flush_log_at_trx_commit": "设为 0 或 2 会丢数据，破坏持久性保证",
    "innodb_doublewrite": "关闭会放大数据损坏风险",
    "sync_binlog": "设为 0 会导致主从数据不一致",
    "binlog_format": "改变 binlog 格式会破坏复制兼容性",
    "log_bin": "关闭 binlog 会丢失复制能力",
    "gtid_mode": "改变 GTID 模式无法回退",
    "transaction_isolation": "改变隔离级别会改变可见性语义",
    "innodb_rollback_on_timeout": "改变超时回滚行为会改变事务结果",
    # --- 数据路径与结构 ---
    "datadir": "存储路径变更无法在线完成",
    "innodb_data_file_path": "数据文件路径变更存在数据丢失风险",
    "innodb_redo_log_capacity": "变更需重建 redo 空间且影响崩溃恢复时间",
    "lower_case_table_names": "改变大小写语义需要重建",
    "default_storage_engine": "改变默认引擎影响新建表行为",
    # --- 连接与认证 ---
    "skip_networking": "关闭网络会导致无法连接",
    "skip_grant_tables": "关闭权限校验，存在严重安全风险",
    "local_infile": "开启本地文件读取存在安全风险",
    # --- 只读副本 ---
    "read_only": "改变只读语义会阻断写入",
    "super_read_only": "改变只读语义会阻断写入",
    "gtid_purged": "清除 GTID 会破坏复制拓扑",
    # --- 通用 ---
    "log_error": "日志路径变更不影响性能且可能中断日志",
    "pid_file": "PID 文件路径无关性能",
    "port": "端口变更会中断连接",
    "socket": "socket 路径变更会中断本地连接",
}


def apply_default_blacklist(space: KnobSpace) -> KnobSpace:
    """应用默认黑名单。"""
    for name, reason in DEFAULT_BLACKLIST.items():
        if name in space.knobs:
            space.blacklist_knob(name, reason)
    return space
