"""eBPF 采集器：内核级透视。

参考 OceanBase DBdoctor 的思路——通过 eBPF 在内核层观测数据库进程，
获得函数级/调用级的资源消耗画像，而不是只看"CPU 用了 80%"这种粗粒度结论。

两种模式：
- probe 模式：使用 bcc 的 opensnoop/execsnoop 等工具（需要 bcc 环境）
- tracepoint 模式：直接读 /sys/kernel/debug/tracing（需要 root）

设计原则：eBPF 不可用时必须优雅降级，绝不能因为缺少内核权限就让整个调优流程失败。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...common.types import BottleneckKind


@dataclass
class EBPFProbeResult:
    """一次 eBPF 探针采集的结果。"""

    probe: str
    ok: bool
    events: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)
    error: str = ""
    duration_sec: float = 0.0

    def top_by(self, key: str, limit: int = 10) -> list[dict[str, Any]]:
        """按指定键排序取 Top N。"""
        return sorted(self.events, key=lambda e: e.get(key, 0), reverse=True)[:limit]


class EBPFCollector:
    """eBPF 探针采集器。

    采集两类信息：
    1. 系统调用/函数调用画像——谁在消耗 CPU，是 futex 还是 epoll 还是 io_uring
    2. 目标进程的线程级负载——哪个线程是热点
    """

    def __init__(self, target_pid: int | None = None, timeout: int = 30):
        self.target_pid = target_pid
        self.timeout = timeout
        self._bcc_available = shutil.which("bcc") is not None or self._has_bcc_python()
        self._tracefs = Path("/sys/kernel/debug/tracing")

    @staticmethod
    def _has_bcc_python() -> bool:
        try:
            import bcc  # type: ignore

            return True
        except ImportError:
            return False

    def is_available(self) -> bool:
        """探测 eBPF 采集能力。"""
        if self._bcc_available:
            return True
        return self._tracefs.exists() and self._tracefs.is_dir()

    def capability(self) -> dict[str, Any]:
        """返回当前环境的 eBPF 能力说明，便于上层降级决策。"""
        return {
            "bcc_available": self._bcc_available,
            "tracefs_available": self._tracefs.exists(),
            "can_trace": self.is_available(),
            "reason": (
                ""
                if self.is_available()
                else "缺少 bcc 或 /sys/kernel/debug/tracing 挂载，内核透视不可用"
            ),
        }

    # ---------- 采集入口 ----------

    def collect(self) -> EBPFProbeResult:
        """执行一次内核透视采集。"""
        if not self.is_available():
            return EBPFProbeResult(
                probe="kernel_perf",
                ok=False,
                error="eBPF 不可用，已降级为系统级指标分析",
            )

        started = time.time()
        results: list[EBPFProbeResult] = []

        if self._bcc_available:
            results.append(self._collect_with_bcc())
        else:
            results.append(self._collect_with_tracepoint())

        merged_events: list[dict[str, Any]] = []
        merged_summary: dict[str, float] = {}
        errors: list[str] = []
        for r in results:
            merged_events.extend(r.events)
            merged_summary.update(r.summary)
            if r.error:
                errors.append(r.error)

        return EBPFProbeResult(
            probe="kernel_perf",
            ok=not errors,
            events=merged_events,
            summary=merged_summary,
            error="; ".join(errors),
            duration_sec=time.time() - started,
        )

    # ---------- bcc 实现 ----------

    def _collect_with_bcc(self) -> EBPFProbeResult:
        """用 bcc 采集函数级延迟画像。"""
        script = """
import sys
from bcc import BPF
b = BPF(text=r'''
#include <uapi/linux/ptrace.h>
#include <linux/sched.h>

BPF_HASH(sched_latency, u64, u64);
BPF_HASH(start, u64, u64);

TRACEPOINT_PROBE(syscalls, sys_enter_futex) {
    u64 ts = bpf_ktime_get_ns();
    u64 pid = bpf_get_current_pid_tgid() >> 32;
    start.update(&pid, &ts);
    return 0;
}

TRACEPOINT_PROBE(syscalls, sys_exit_futex) {
    u64 ts = bpf_ktime_get_ns();
    u64 pid = bpf_get_current_pid_tgid() >> 32;
    u64 *sp = start.lookup(&pid);
    if (sp) {
        u64 delta = ts - *sp;
        u64 count = sched_latency.lookup(&pid);
        if (count) { count += delta; } else { count = delta; }
        sched_latency.update(&pid, &count);
        start.delete(&pid);
    }
    return 0;
}
''')
b["start"].clear()
b["sched_latency"].clear()
import time
time.sleep(10)
for k, v in b["sched_latency"].items():
    print(f"{{\"pid\": {k.value}, \"futex_latency_ns\": {v.value}}}")
"""
        try:
            proc = subprocess.run(
                ["python3", "-c", script],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            return EBPFProbeResult(probe="bcc_futex", ok=False, error=str(exc))

        if proc.returncode != 0:
            return EBPFProbeResult(
                probe="bcc_futex",
                ok=False,
                error=proc.stderr.strip()[:500] or "bcc 执行失败",
            )

        events: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        summary: dict[str, float] = {}
        if events:
            total = sum(e.get("futex_latency_ns", 0) for e in events)
            summary["futex_latency_total_ns"] = float(total)
            summary["futex_wait_threads"] = float(len(events))

        return EBPFProbeResult(probe="bcc_futex", ok=True, events=events, summary=summary)

    # ---------- tracepoint 实现 ----------

    def _collect_with_tracepoint(self) -> EBPFProbeResult:
        """用 tracepoint 统计调度事件，无需 bcc。"""
        events_dir = self._tracefs / "events"
        if not events_dir.exists():
            return EBPFProbeResult(
                probe="tracepoint_sched",
                ok=False,
                error="tracepoint 目录不存在",
            )

        events: list[dict[str, Any]] = []
        summary: dict[str, float] = {}

        # 统计调度切换次数与等待时间
        sched_stats = self._tracefs / "sched" / "sched_stat"
        if sched_stats.exists():
            try:
                content = sched_stats.read_text()
                for line in content.splitlines():
                    parts = line.split()
                    if len(parts) >= 3 and parts[0] == "sched_switch":
                        events.append({
                            "cpu": int(parts[1]),
                            "wait_ns": int(parts[4]) if len(parts) > 4 else 0,
                        })
                summary["sched_switch_count"] = float(len(events))
                if events:
                    summary["avg_sched_wait_ns"] = sum(e["wait_ns"] for e in events) / len(events)
            except OSError as exc:
                return EBPFProbeResult(probe="tracepoint_sched", ok=False, error=str(exc))

        # 进程级 CPU 统计
        proc_schedstat = Path("/proc") / str(self.target_pid) / "schedstat"
        if proc_schedstat.exists():
            try:
                fields = proc_schedstat.read_text().split()
                if len(fields) >= 3:
                    summary["target_run_time_ns"] = float(fields[0])
                    summary["target_wait_time_ns"] = float(fields[1])
                    summary["target_timeslices"] = float(fields[2])
            except OSError:
                pass

        return EBPFProbeResult(probe="tracepoint_sched", ok=True, events=events, summary=summary)

    # ---------- 分析 ----------

    def analyze(self, result: EBPFProbeResult) -> list[dict[str, Any]]:
        """从探针数据中提取瓶颈线索。"""
        findings: list[dict[str, Any]] = []
        if not result.ok and not result.events:
            return findings

        summary = result.summary

        # futex 等待占比高 → 锁竞争
        futex_total = summary.get("futex_latency_total_ns", 0.0)
        run_time = summary.get("target_run_time_ns", 0.0)
        if futex_total > 0 and run_time > 0:
            ratio = futex_total / run_time
            if ratio > 0.3:
                findings.append({
                    "kind": BottleneckKind.LOCK.value,
                    "confidence": min(1.0, ratio),
                    "summary": f"锁等待占运行时间 {ratio:.0%}，存在明显锁竞争",
                    "evidence": [f"futex_latency_total_ns={futex_total:.0f}"],
                })

        # 调度等待时间占比高 → CPU 争用
        avg_wait = summary.get("avg_sched_wait_ns", 0.0)
        timeslices = summary.get("target_timeslices", 0.0)
        if avg_wait > 0 and timeslices > 0:
            total_wait = avg_wait * timeslices
            if total_wait > run_time * 0.5 and run_time > 0:
                findings.append({
                    "kind": BottleneckKind.CPU.value,
                    "confidence": min(1.0, total_wait / max(run_time, 1)),
                    "summary": f"进程调度等待时间占比 {total_wait / max(run_time, 1):.0%}，CPU 争用严重",
                    "evidence": [f"avg_sched_wait_ns={avg_wait:.0f}", f"timeslices={timeslices:.0f}"],
                })

        return findings
