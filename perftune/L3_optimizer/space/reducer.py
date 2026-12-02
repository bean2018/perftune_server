"""L3 寻优层：搜索空间缩减。

这是 GPTuner（VLDB 2024）的核心思想，也是整个寻优层效率的关键——
**先把搜索空间砍掉 90%，再精细搜索**。

三级缩减，从便宜到贵：
1. 知识驱动（GPTuner）：LLM + 手册 + 论坛 → 结构化知识 → 选旋钮 + 定范围
2. 重要性排序（OtterTune）：Lasso 特征选择，增量式扩展旋钮数量
3. 敏感度聚类（SCARF）：按对旋钮的敏感度聚类，只采代表性区域

分工原则：**LLM 负责缩小空间，传统优化器负责精细搜索**。
让 LLM 直接猜参数是不可靠的——它的优势是"读懂文档"，不是"数值优化"。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from ...common.types import Knob
from .knob_space import KnobSpace, apply_default_blacklist


class LLMClient(Protocol):
    """LLM 客户端协议。

    抽象出来是为了让寻优层不依赖具体厂商 SDK，也便于测试时替换为假实现。
    """

    def complete(self, prompt: str, system: str = "", **kwargs) -> str:
        ...


@dataclass
class KnowledgeEntry:
    """一条调优知识。

    来源：官方手册 / LLM 生成 / 技术论坛 / 历史调优经验。
    """

    subject: str
    """知识主体，通常是旋钮名。"""

    content: str
    source: str = "manual"
    confidence: float = 0.5
    relations: dict[str, str] = field(default_factory=dict)
    """关系：affects / conflicts_with / requires / tuned_by。"""

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "content": self.content,
            "source": self.source,
            "confidence": self.confidence,
            "relations": self.relations,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeEntry":
        return cls(
            subject=data["subject"],
            content=data["content"],
            source=data.get("source", "manual"),
            confidence=float(data.get("confidence", 0.5)),
            relations=data.get("relations", {}),
        )


class TuningLake:
    """调优知识库（GPTuner 的 Tuning Lake）。

    收集异构知识 → 统一成机器可读的结构化视图 → 用于驱动搜索。
    """

    def __init__(self, entries: list[KnowledgeEntry] | None = None):
        self.entries: list[KnowledgeEntry] = entries or []
        self._index: dict[str, list[KnowledgeEntry]] = {}

    def add(self, entry: KnowledgeEntry) -> None:
        self.entries.append(entry)
        self._index.setdefault(entry.subject, []).append(entry)

    def extend(self, entries: Iterable[KnowledgeEntry]) -> None:
        for entry in entries:
            self.add(entry)

    def for_subject(self, subject: str) -> list[KnowledgeEntry]:
        return self._index.get(subject, [])

    def subjects(self) -> list[str]:
        return sorted(self._index.keys())

    def to_dict(self) -> dict[str, Any]:
        return {"entries": [e.to_dict() for e in self.entries]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TuningLake":
        return cls([KnowledgeEntry.from_dict(e) for e in data.get("entries", [])])

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "TuningLake":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    # ---------- 知识构建 ----------

    @classmethod
    def from_knobs(cls, space: KnobSpace) -> "TuningLake":
        """从旋钮自身的元数据构建初始知识库。"""
        lake = cls()
        for knob in space.knobs.values():
            lake.add(KnowledgeEntry(
                subject=knob.name,
                content=knob.description or f"{knob.name} ({knob.unit})",
                source=knob.source,
                confidence=0.6 if knob.description else 0.3,
                relations={"group": knob.group},
            ))
        return lake

    @classmethod
    def from_llm(
        cls,
        space: KnobSpace,
        llm: LLMClient,
        workload_signature: str,
        target_desc: str = "",
    ) -> "TuningLake":
        """用 LLM 从旋钮元数据中提炼调优知识。

        这是 GPTuner 的核心步骤——不是让 LLM 直接给参数值，
        而是让它产出"哪个旋钮对什么负载有用"的结构化知识。
        """
        lake = cls.from_knobs(space)
        knobs_text = space.to_prompt_context(limit=300)

        system = (
            "你是一位资深数据库内核专家，擅长从数据库参数手册中提炼性能调优知识。\n"
            "你的输出会被解析为 JSON，请严格遵守格式，不要输出多余文字。"
        )
        prompt = f"""
请分析以下数据库参数，针对给定负载提炼调优知识。

目标系统: {target_desc or space.target.value}
负载特征: {workload_signature or "未知"}

可用参数:
{knobs_text}

请为**最可能影响性能的 30 个参数**输出知识条目，格式为严格的 JSON 数组：
[
  {{
    "subject": "参数名",
    "content": "这个参数在什么情况下有用，调大或调小的效果是什么（1-2 句）",
    "direction": "increase" | "decrease" | "context",
    "confidence": 0.0-1.0,
    "affects": ["受影响的其它参数名"]
  }}
]

注意：
- 只输出 JSON 数组，不要 markdown 代码块
- subject 必须来自上面的参数列表
- 涉及数据丢失、持久性改变、复制一致性的参数，confidence 设为 0 且不推荐调整
"""
        try:
            raw = llm.complete(prompt, system=system)
        except Exception:
            return lake

        for entry in _parse_json_entries(raw):
            lake.add(KnowledgeEntry(
                subject=entry.get("subject", ""),
                content=entry.get("content", ""),
                source="llm",
                confidence=float(entry.get("confidence", 0.5)),
                relations={
                    "direction": entry.get("direction", "context"),
                    "affects": entry.get("affects", []),
                },
            ))
        return lake


def _parse_json_entries(raw: str) -> list[dict[str, Any]]:
    """从 LLM 回复中稳健地提取 JSON 数组。"""
    if not raw:
        return []
    text = raw.strip()

    # 去掉 markdown 代码块
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [p for p in parsed if isinstance(p, dict)]
        if isinstance(parsed, dict):
            for key in ("entries", "knobs", "results", "data"):
                if isinstance(parsed.get(key), list):
                    return [p for p in parsed[key] if isinstance(p, dict)]
    except json.JSONDecodeError:
        pass

    # 兜底：找第一个 [ ... ] 片段
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [p for p in parsed if isinstance(p, dict)]
        except json.JSONDecodeError:
            pass
    return []


@dataclass
class ReductionResult:
    """空间缩减的结果。"""

    selected_knobs: list[str]
    """选中的旋钮。"""

    ranges: dict[str, tuple[Any, Any]]
    """每个旋钮缩减后的取值范围。"""

    reasoning: str = ""
    score_by_knob: dict[str, float] = field(default_factory=dict)
    """各旋钮的重要性得分。"""

    dropped_count: int = 0
    total_count: int = 0

    @property
    def reduction_ratio(self) -> float:
        if not self.total_count:
            return 0.0
        return self.dropped_count / self.total_count


class SpaceReducer:
    """搜索空间缩减器。

    组合三种策略：
    - 知识驱动（LLM）：选重要旋钮 + 定合理范围
    - 重要性排序：基于历史调优数据给旋钮打分
    - 安全过滤：无条件排除黑名单
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        max_knobs: int = 20,
        shrink_ratio: float = 0.5,
        # 范围收缩比例——只保留原范围的中间部分，留出调整余地
        min_confidence: float = 0.3,
    ):
        self.llm = llm
        self.max_knobs = max_knobs
        self.shrink_ratio = shrink_ratio
        self.min_confidence = min_confidence

    def reduce(
        self,
        space: KnobSpace,
        workload_signature: str = "",
        history_scores: dict[str, float] | None = None,
        target_desc: str = "",
    ) -> ReductionResult:
        """执行空间缩减。"""
        apply_default_blacklist(space)
        candidates = space.available()
        total = len(candidates)
        scores: dict[str, float] = {}

        # --- 1. LLM 知识打分 ---
        lake = TuningLake.from_knobs(space)
        if self.llm is not None:
            lake = TuningLake.from_llm(space, self.llm, workload_signature, target_desc)
            for entry in lake.entries:
                if entry.source != "llm":
                    continue
                prior = scores.get(entry.subject, 0.0)
                scores[entry.subject] = max(prior, entry.confidence)

        # --- 2. 历史数据打分 ---
        if history_scores:
            for name, score in history_scores.items():
                scores[name] = scores.get(name, 0.0) + score

        # --- 3. 分组保底 ---
        # 避免所有旋钮都来自同一个组，保证搜索空间的多样性
        by_group: dict[str, list[Knob]] = {}
        for knob in candidates:
            by_group.setdefault(knob.group, []).append(knob)

        selected: list[str] = []
        # 先按组取最优的若干个
        per_group_quota = max(2, self.max_knobs // max(1, len(by_group)))
        for group, knobs in sorted(by_group.items()):
            knobs.sort(key=lambda k: scores.get(k.name, 0.3), reverse=True)
            for knob in knobs[:per_group_quota]:
                if len(selected) < self.max_knobs:
                    selected.append(knob.name)

        # 再按全局得分补足
        remaining = sorted(
            candidates, key=lambda k: scores.get(k.name, 0.3), reverse=True
        )
        for knob in remaining:
            if len(selected) >= self.max_knobs:
                break
            if knob.name not in selected:
                selected.append(knob.name)

        selected_set = set(selected)

        # --- 4. 范围收缩 ---
        ranges: dict[str, tuple[Any, Any]] = {}
        for name in selected:
            knob = space.get(name)
            if knob is None:
                continue
            ranges[name] = self._shrink_range(knob)

        reasoning = (
            f"从 {total} 个候选旋钮中选出 {len(selected)} 个"
            f"（缩减 {total - len(selected)} 个，占比 {(total - len(selected)) / max(1, total):.0%}）；"
            f"策略：知识驱动 + 历史评分 + 分组保底 + 黑名单过滤"
        )

        return ReductionResult(
            selected_knobs=selected,
            ranges=ranges,
            reasoning=reasoning,
            score_by_knob=scores,
            dropped_count=total - len(selected),
            total_count=total,
        )

    def _shrink_range(self, knob: Knob) -> tuple[Any, Any]:
        """收缩单个旋钮的取值范围。"""
        lo, hi = knob.min_value, knob.max_value
        if lo is None or hi is None:
            return (lo, hi)
        if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
            return (lo, hi)
        if lo == hi:
            return (lo, hi)

        span = hi - lo
        # 保留中间 (1 - shrink_ratio) 的区间，两端各留 shrink_ratio/2 的余量
        margin = span * self.shrink_ratio / 2.0
        new_lo = lo + margin
        new_hi = hi - margin

        if isinstance(lo, int) and isinstance(hi, int):
            return (int(math.ceil(new_lo)), int(math.floor(new_hi)))
        return (new_lo, new_hi)


class LassoRanker:
    """Lasso 特征选择（OtterTune 的 Knob Identification）。

    用历史调优数据（配置 → 性能）计算各旋钮的重要性排序。
    """

    def __init__(self, max_knobs: int = 20):
        self.max_knobs = max_knobs

    def rank(
        self,
        records: list[tuple[dict[str, Any], float]],
    ) -> dict[str, float]:
        """基于历史调优记录给旋钮打分。

        records: [(配置快照, 性能值)]，性能值越大越好。
        """
        if len(records) < 3:
            return {}

        knob_names = set()
        for config, _ in records:
            knob_names |= set(config.keys())
        if not knob_names:
            return {}

        performances = [perf for _, perf in records]

        scores: dict[str, float] = {}
        for name in knob_names:
            values = []
            for config, _ in records:
                value = config.get(name)
                if isinstance(value, (int, float)):
                    values.append(float(value))
                else:
                    values.append(0.0)
            score = self._correlation(values, performances)
            if score is not None:
                scores[name] = abs(score)

        # 归一化到 0-1
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {k: v / max_score for k, v in scores.items()}

        return scores

    @staticmethod
    def _correlation(xs: list[float], ys: list[float]) -> float | None:
        n = min(len(xs), len(ys))
        if n < 3:
            return None
        mean_x = sum(xs[:n]) / n
        mean_y = sum(ys[:n]) / n
        cov = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(n))
        var_x = sum((xs[i] - mean_x) ** 2 for i in range(n))
        var_y = sum((ys[i] - mean_y) ** 2 for i in range(n))
        if var_x <= 0 or var_y <= 0:
            return None
        return cov / math.sqrt(var_x * var_y)
