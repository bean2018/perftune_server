"""L2 归因层：瓶颈分析器。

输入：系统指标 + 数据库内部指标 + eBPF 内核画像 + 执行计划信息
输出：结构化的 Attribution（瓶颈类型 + 置信度 + 证据 + 建议方向）

设计原则：
1. **证据驱动**——每个结论必须附带支撑证据，不做无根据的推测
2. **置信度分级**——低置信度结论不应触发激进配置变更
3. **优先级排序**——多个瓶颈同时存在时，指引调优层先处理哪个
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ...common.types import Attribution, BottleneckKind, TargetType
from ..collectors.db_metrics import DBMetrics
from ..collectors.ebpf import EBPFCollector, EBPFProbeResult
from ..collectors.system import SystemSampler, SystemSnapshot


@dataclass
class AttributionInput:
    """归因输入。"""

    system_snapshots: list[SystemSnapshot] = field(default_factory=list)
    db_metrics: list[DBMetrics] = field(default_factory=list)
    ebpf: EBPFProbeResult | None = None
    execution_plans: list[dict[str, Any]] = field(default_factory=list)
    """EXPLAIN 结果，用于识别查询计划问题。"""

    slow_queries: list[dict[str, Any]] = field(default_factory=list)
    """慢查询样本。"""

    target: TargetType = TargetType.MYSQL
    objective_metrics: dict[str, float] = field(default_factory=dict)
    """本轮实测的性能指标，用于交叉验证。"""


class Attributor:
    """瓶颈归因器。"""

    def __init__(
        self,
        min_confidence: float = 0.3,
        cpu_threshold: float = 85.0,
        memory_threshold: float = 90.0,
        io_threshold: float = 80.0,
        lock_threshold: float = 0.3,
    ):
        self.min_confidence = min_confidence
        self.cpu_threshold = cpu_threshold
        self.memory_threshold = memory_threshold
        self.io_threshold = io_threshold
        self.lock_threshold = lock_threshold

    def analyze(self, data: AttributionInput) -> list[Attribution]:
        """执行归因分析，返回按优先级排序的结论。"""
        findings: list[Attribution] = []

        findings.extend(self._analyze_system(data))
        findings.extend(self._analyze_db(data))
        findings.extend(self._analyze_ebpf(data))
        findings.extend(self._analyze_plans(data))
        findings.extend(self._analyze_slow_queries(data))

        # 过滤低置信度结论
        findings = [f for f in findings if f.confidence >= self.min_confidence]

        # 按置信度降序
        findings.sort(key=lambda f: f.confidence, reverse=True)
        return findings

    # ---------- 系统层 ----------

    def _analyze_system(self, data: AttributionInput) -> list[Attribution]:
        out: list[Attribution] = []
        if not data.system_snapshots:
            return out

        cpu_values = [s.cpu_percent for s in data.system_snapshots]
        mem_values = [s.memory_used_pct for s in data.system_snapshots]
        write_values = [s.disk_write_bytes_per_sec for s in data.system_snapshots]
        read_values = [s.disk_read_bytes_per_sec for s in data.system_snapshots]
        ctx_values = [s.context_switches_per_sec for s in data.system_snapshots]

        cpu_max = max(cpu_values)
        cpu_avg = sum(cpu_values) / len(cpu_values)

        if cpu_max >= self.cpu_threshold:
            confidence = min(1.0, (cpu_max - self.cpu_threshold) / (100 - self.cpu_threshold) + 0.5)
            top = ""
            hottest = max(data.system_snapshots, key=lambda s: s.cpu_percent)
            if hottest.top_processes:
                top = hottest.top_processes[0]["name"]
            out.append(Attribution(
                kind=BottleneckKind.CPU,
                confidence=confidence,
                summary=f"CPU 峰值 {cpu_max:.1f}%，均值 {cpu_avg:.1f}%，已达饱和",
                evidence=[
                    f"cpu_percent max={cpu_max:.1f} avg={cpu_avg:.1f}",
                    f"load_avg_1m={data.system_snapshots[-1].load_avg_1m:.2f}",
                ] + ([f"最热进程: {top}"] if top else []),
                metrics={"cpu_max": cpu_max, "cpu_avg": cpu_avg, "load_avg": data.system_snapshots[-1].load_avg_1m},
                layer_hint="reduce_cpu_intensity",
            ))

        mem_max = max(mem_values)
        if mem_max >= self.memory_threshold:
            confidence = min(1.0, (mem_max - self.memory_threshold) / (100 - self.memory_threshold) + 0.5)
            out.append(Attribution(
                kind=BottleneckKind.MEMORY,
                confidence=confidence,
                summary=f"内存使用率峰值 {mem_max:.1f}%，存在换页/驱逐风险",
                evidence=[
                    f"mem_used_pct max={mem_max:.1f}",
                    f"swap_used_pct={data.system_snapshots[-1].swap_used_pct:.1f}",
                ],
                metrics={"mem_max": mem_max, "swap_pct": data.system_snapshots[-1].swap_used_pct},
                layer_hint="tune_memory",
            ))

        io_max = max(write_values + read_values)
        io_avg = (sum(write_values) + sum(read_values)) / (len(write_values) + len(read_values))
        if io_max > 50 * 1024 * 1024:  # 50 MB/s 视为显著 IO
            confidence = min(1.0, io_max / (500 * 1024 * 1024))
            out.append(Attribution(
                kind=BottleneckKind.IO,
                confidence=confidence,
                summary=f"磁盘 IO 峰值 {io_max / 1024 / 1024:.1f} MB/s，IO 可能成为瓶颈",
                evidence=[
                    f"disk_read_bps max={max(read_values):.0f}",
                    f"disk_write_bps max={max(write_values):.0f}",
                ],
                metrics={"io_max_bps": io_max, "io_avg_bps": io_avg},
                layer_hint="tune_io",
            ))

        ctx_max = max(ctx_values) if ctx_values else 0.0
        if ctx_max > 50000:
            out.append(Attribution(
                kind=BottleneckKind.CPU,
                confidence=min(0.8, ctx_max / 200000),
                summary=f"上下文切换峰值 {ctx_max:.0f}/s，可能存在线程争用",
                evidence=[f"context_switches_per_sec max={ctx_max:.0f}"],
                metrics={"ctx_max": ctx_max},
                layer_hint="tune_concurrency",
            ))

        return out

    # ---------- 数据库内部 ----------

    def _analyze_db(self, data: AttributionInput) -> list[Attribution]:
        out: list[Attribution] = []
        if not data.db_metrics:
            return out

        latest = data.db_metrics[-1]
        if not latest.ok:
            return out

        m = latest.metrics

        # 缓冲池命中率低 → 内存不足
        hit = m.get("buffer_hit_ratio")
        if hit is not None and hit < 0.95:
            out.append(Attribution(
                kind=BottleneckKind.MEMORY,
                confidence=min(1.0, (0.99 - hit) * 10),
                summary=f"缓冲池命中率仅 {hit:.1%}，大量请求落到磁盘",
                evidence=[f"buffer_hit_ratio={hit:.4f}"],
                metrics={"buffer_hit_ratio": hit},
                layer_hint="increase_buffer_pool",
            ))

        # 全表扫描比例高
        scan_ratio = m.get("scan_ratio")
        if scan_ratio is not None and scan_ratio > 0.3:
            out.append(Attribution(
                kind=BottleneckKind.QUERY_PLAN,
                confidence=min(1.0, scan_ratio),
                summary=f"全表扫描占比 {scan_ratio:.1%}，缺少有效索引",
                evidence=[f"scan_ratio={scan_ratio:.4f}"],
                suspects=[t.get("table", "") for t in data.slow_queries if t.get("table")],
                metrics={"scan_ratio": scan_ratio},
                layer_hint="add_index",
            ))

        # 临时表落盘
        tmp_ratio = m.get("tmp_table_ratio")
        if tmp_ratio is not None and tmp_ratio > 0.1:
            out.append(Attribution(
                kind=BottleneckKind.MEMORY,
                confidence=min(0.9, tmp_ratio),
                summary=f"{tmp_ratio:.1%} 的临时表落盘，排序/分组内存不足",
                evidence=[f"tmp_table_ratio={tmp_ratio:.4f}"],
                metrics={"tmp_table_ratio": tmp_ratio},
                layer_hint="increase_sort_buffer",
            ))

        # 锁等待
        lock_waits = m.get("row_lock_waits", 0.0) + m.get("table_locks_waited", 0.0)
        if lock_waits > 0:
            out.append(Attribution(
                kind=BottleneckKind.LOCK,
                confidence=min(0.9, 0.4 + lock_waits / 1000.0),
                summary=f"检测到 {lock_waits:.0f} 次锁等待",
                evidence=[f"row_lock_waits={m.get('row_lock_waits', 0)}",
                          f"table_locks_waited={m.get('table_locks_waited', 0)}"],
                metrics={"lock_waits": lock_waits},
                layer_hint="tune_lock_wait",
            ))

        # 死锁
        deadlocks = m.get("deadlocks", 0.0)
        if deadlocks > 0:
            out.append(Attribution(
                kind=BottleneckKind.LOCK,
                confidence=min(1.0, 0.6 + deadlocks / 100),
                summary=f"检测到 {deadlocks:.0f} 次死锁",
                evidence=[f"deadlocks={deadlocks}"],
                metrics={"deadlocks": deadlocks},
                layer_hint="investigate_deadlock",
            ))

        return out

    # ---------- eBPF ----------

    def _analyze_ebpf(self, data: AttributionInput) -> list[Attribution]:
        if not data.ebpf:
            return []
        collector = EBPFCollector()
        out: list[Attribution] = []
        for finding in collector.analyze(data.ebpf):
            out.append(Attribution(
                kind=BottleneckKind(finding["kind"]),
                confidence=finding["confidence"],
                summary=finding["summary"],
                evidence=finding["evidence"],
                metrics={},
                layer_hint="kernel_tuning",
            ))
        return out

    # ---------- 执行计划 ----------

    def _analyze_plans(self, data: AttributionInput) -> list[Attribution]:
        out: list[Attribution] = []
        if not data.execution_plans:
            return out

        full_scans = 0
        filesorts = 0
        tmp_tables = 0
        total = len(data.execution_plans)

        for plan in data.execution_plans:
            text = str(plan.get("plan", plan.get("text", ""))).upper()
            if "FULL SCAN" in text or "TABLE SCAN" in text or "Seq Scan" in text:
                full_scans += 1
            if "FILESORT" in text or "Sort" in text:
                filesorts += 1
            if "TEMPORARY" in text or "temp" in text.lower():
                tmp_tables += 1

        if full_scans > 0:
            ratio = full_scans / total
            out.append(Attribution(
                kind=BottleneckKind.QUERY_PLAN,
                confidence=min(1.0, ratio * 1.2),
                summary=f"{full_scans}/{total} 个查询的执行计划包含全表扫描",
                evidence=[f"full_scan_ratio={ratio:.2f}"],
                suspects=list({p.get("sql", "")[:80] for p in data.execution_plans if p.get("sql")})[:5],
                metrics={"full_scan_ratio": ratio},
                layer_hint="add_index",
            ))

        if filesorts > 0:
            ratio = filesorts / total
            out.append(Attribution(
                kind=BottleneckKind.MEMORY,
                confidence=min(0.85, ratio),
                summary=f"{filesorts}/{total} 个查询使用文件排序，排序缓冲区可能不足",
                evidence=[f"filesort_ratio={ratio:.2f}"],
                metrics={"filesort_ratio": ratio},
                layer_hint="increase_sort_buffer",
            ))

        return out

    # ---------- 慢查询 ----------

    def _analyze_slow_queries(self, data: AttributionInput) -> list[Attribution]:
        out: list[Attribution] = []
        if not data.slow_queries:
            return out

        # 聚合到表级别
        table_stats: dict[str, dict[str, float]] = {}
        for query in data.slow_queries:
            table = query.get("table")
            if not table:
                continue
            entry = table_stats.setdefault(table, {"count": 0, "total_time": 0.0})
            entry["count"] += 1
            entry["total_time"] += float(query.get("latency_ms", 0) or 0)

        if not table_stats:
            return out

        hottest = max(table_stats.items(), key=lambda kv: kv[1]["total_time"])
        table, stats = hottest
        share = stats["total_time"] / max(
            1.0, sum(s["total_time"] for s in table_stats.values())
        )

        out.append(Attribution(
            kind=BottleneckKind.QUERY_PLAN,
            confidence=min(1.0, share),
            summary=f"表 {table} 占慢查询总耗时的 {share:.0%}（{stats['count']:.0f} 次）",
            evidence=[f"table={table}", f"total_time_ms={stats['total_time']:.0f}"],
            suspects=[table],
            metrics={"share": share, "count": stats["count"]},
            layer_hint="focus_table",
        ))

        return out


def summarize_attributions(attributions: list[Attribution]) -> str:
    """把归因结论汇总成人类可读的文本，供报告使用。"""
    if not attributions:
        return "未发现显著瓶颈。"

    lines = ["瓶颈归因结论："]
    for i, attr in enumerate(attributions, 1):
        lines.append(f"{i}. [{attr.kind.value}] {attr.summary}（置信度 {attr.confidence:.0%}）")
        if attr.evidence:
            for evidence in attr.evidence[:3]:
                lines.append(f"   证据: {evidence}")
        if attr.suspects:
            lines.append(f"   可疑对象: {', '.join(str(s) for s in attr.suspects[:3])}")
        if attr.layer_hint:
            lines.append(f"   建议方向: {attr.layer_hint}")
    return "\n".join(lines)
