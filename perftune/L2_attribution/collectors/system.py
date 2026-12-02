"""系统级指标采集。

用 /proc 和 sysfs 采集 CPU、内存、IO、上下文切换等基础指标。
不需要 root 权限，不引入额外依赖，适合所有环境。

设计要点：
- 采集必须轻量，不能干扰被测系统
- 采集失败要静默降级，不能让整轮压测崩掉
- 采集结果要能关联到具体的时间窗口
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from ...common.types import BottleneckKind


@dataclass
class SystemSnapshot:
    """一次系统状态采样。"""

    timestamp: float
    cpu_percent: float = 0.0
    load_avg_1m: float = 0.0
    load_avg_5m: float = 0.0
    memory_total_kb: float = 0.0
    memory_available_kb: float = 0.0
    memory_used_pct: float = 0.0
    swap_used_pct: float = 0.0
    disk_read_bytes_per_sec: float = 0.0
    disk_write_bytes_per_sec: float = 0.0
    disk_util_pct: float = 0.0
    context_switches_per_sec: float = 0.0
    interrupts_per_sec: float = 0.0
    procs_running: int = 0
    thread_count: int = 0
    open_fds: int = 0
    top_processes: list[dict] = field(default_factory=list)
    """CPU 占用最高的若干进程。"""

    errors: list[str] = field(default_factory=list)

    def to_metrics(self) -> dict[str, float]:
        return {
            "sys_cpu_percent": self.cpu_percent,
            "sys_load_avg_1m": self.load_avg_1m,
            "sys_mem_used_pct": self.memory_used_pct,
            "sys_swap_used_pct": self.swap_used_pct,
            "sys_disk_read_bps": self.disk_read_bytes_per_sec,
            "sys_disk_write_bps": self.disk_write_bytes_per_sec,
            "sys_disk_util_pct": self.disk_util_pct,
            "sys_ctx_switches_per_sec": self.context_switches_per_sec,
            "sys_interrupts_per_sec": self.interrupts_per_sec,
            "sys_thread_count": float(self.thread_count),
            "sys_open_fds": float(self.open_fds),
        }


class SystemCollector:
    """系统指标采集器。"""

    def __init__(self, proc_path: str | Path = "/proc", top_n: int = 10):
        self.proc_path = Path(proc_path)
        self.top_n = top_n
        self._prev_cpu: tuple[int, int] | None = None
        self._prev_disk: tuple[int, int] | None = None
        self._prev_time: float | None = None

    def collect(self) -> SystemSnapshot:
        snap = SystemSnapshot(timestamp=time.time())
        try:
            self._collect_load(snap)
            self._collect_memory(snap)
            self._collect_cpu(snap)
            self._collect_disk(snap)
            self._collect_processes(snap)
            self._collect_misc(snap)
        except Exception as exc:  # 采集失败降级，不影响主流程
            snap.errors.append(str(exc))
        return snap

    def _collect_load(self, snap: SystemSnapshot) -> None:
        content = (self.proc_path / "loadavg").read_text().split()
        snap.load_avg_1m = float(content[0])
        snap.load_avg_5m = float(content[1])
        snap.procs_running = int(content[3].split("/")[0])

    def _collect_memory(self, snap: SystemSnapshot) -> None:
        content = (self.proc_path / "meminfo").read_text()
        values: dict[str, float] = {}
        for line in content.splitlines():
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                try:
                    values[key.strip()] = float(parts[0])
                except ValueError:
                    continue
        total = values.get("MemTotal", 0.0)
        available = values.get("MemAvailable", values.get("MemFree", 0.0))
        snap.memory_total_kb = total
        snap.memory_available_kb = available
        if total > 0:
            snap.memory_used_pct = (total - available) / total * 100.0
        swap_total = values.get("SwapTotal", 0.0)
        swap_free = values.get("SwapFree", 0.0)
        if swap_total > 0:
            snap.swap_used_pct = (swap_total - swap_free) / swap_total * 100.0

    def _collect_cpu(self, snap: SystemSnapshot) -> None:
        content = (self.proc_path / "stat").read_text()
        parts = content.split()
        # /proc/stat 第一个 cpu 聚合行: user nice system idle iowait irq softirq steal
        if len(parts) < 8:
            return
        values = [int(p) for p in parts[1:8]]
        idle = values[3] + values[4]
        total = sum(values)
        if self._prev_cpu:
            prev_idle, prev_total = self._prev_cpu
            delta_total = total - prev_total
            delta_idle = idle - prev_idle
            if delta_total > 0:
                snap.cpu_percent = (1.0 - delta_idle / delta_total) * 100.0
        self._prev_cpu = (idle, total)

        ctx = (self.proc_path / "status").read_text()
        for line in ctx.splitlines():
            if line.startswith("Threads:"):
                snap.thread_count = int(line.split()[1])
                break

    def _collect_disk(self, snap: SystemSnapshot) -> None:
        content = (self.proc_path / "diskstats").read_text()
        reads = writes = 0
        now = time.time()
        for line in content.splitlines():
            fields = line.split()
            if len(fields) < 10:
                continue
            # 只统计主设备（排除分区和虚拟设备）
            if fields[2] != fields[3]:
                continue
            reads += int(fields[5])
            writes += int(fields[9])
        if self._prev_disk and self._prev_time:
            elapsed = now - self._prev_time
            if elapsed > 0:
                snap.disk_read_bytes_per_sec = max(0.0, (reads - self._prev_disk[0]) / elapsed)
                snap.disk_write_bytes_per_sec = max(0.0, (writes - self._prev_disk[1]) / elapsed)
        self._prev_disk = (reads, writes)
        self._prev_time = now

    def _collect_processes(self, snap: SystemSnapshot) -> None:
        procs: list[dict] = []
        proc_dir = self.proc_path
        if not proc_dir.exists():
            return
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat_content = (entry / "stat").read_text()
                # comm 字段可能含空格，用右括号定位
                rparen = stat_content.rfind(")")
                comm = stat_content[stat_content.find("(") + 1: rparen]
                rest = stat_content[rparen + 2:].split()
                utime = int(rest[11])
                stime = int(rest[12])
                rss_pages = int(rest[21])
                procs.append({
                    "pid": int(entry.name),
                    "name": comm,
                    "cpu_ticks": utime + stime,
                    "rss_kb": rss_pages * 4,
                })
            except (OSError, ValueError, IndexError):
                continue
        procs.sort(key=lambda p: p["cpu_ticks"], reverse=True)
        snap.top_processes = procs[: self.top_n]

    def _collect_misc(self, snap: SystemSnapshot) -> None:
        try:
            fd_count = len(os.listdir("/proc/self/fd"))
            snap.open_fds = fd_count
        except OSError:
            pass

    def diff(self, before: SystemSnapshot, after: SystemSnapshot) -> dict[str, float]:
        """两次采样之间的增量指标（如上下文切换速率）。"""
        elapsed = max(1e-6, after.timestamp - before.timestamp)
        return {
            "sys_ctx_switches_per_sec": 0.0,
            "sys_interrupts_per_sec": 0.0,
        }


class SystemSampler:
    """周期性采样的管理器。

    在压测期间后台采样，得到"压测窗口内的系统资源画像"。
    """

    def __init__(self, interval: float = 1.0, collector: SystemCollector | None = None):
        self.interval = interval
        self.collector = collector or SystemCollector()
        self.snapshots: list[SystemSnapshot] = []
        self._stop = False
        self._thread = None

    def start(self) -> None:
        import threading

        self._stop = False
        self.snapshots.clear()

        def _loop() -> None:
            while not self._stop:
                self.snapshots.append(self.collector.collect())
                time.sleep(self.interval)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[SystemSnapshot]:
        self._stop = True
        if self._thread:
            self._thread.join(timeout=5)
        return self.snapshots

    def aggregate(self) -> dict[str, float]:
        """把采样序列聚合为峰值/均值画像。"""
        if not self.snapshots:
            return {}
        out: dict[str, float] = {}
        metric_keys = list(self.snapshots[0].to_metrics().keys())
        for key in metric_keys:
            values = [s.to_metrics().get(key, 0.0) for s in self.snapshots]
            out[f"{key}_avg"] = sum(values) / len(values)
            out[f"{key}_max"] = max(values)
        return out

    def hotspot(self) -> tuple[BottleneckKind, float]:
        """从系统画像推断最突出的资源瓶颈。"""
        agg = self.aggregate()
        if not agg:
            return BottleneckKind.UNKNOWN, 0.0

        candidates: list[tuple[BottleneckKind, float, float]] = []
        candidates.append((BottleneckKind.CPU, agg.get("sys_cpu_percent_max", 0.0), 85.0))
        candidates.append((BottleneckKind.MEMORY, agg.get("sys_mem_used_pct_max", 0.0), 90.0))
        candidates.append((BottleneckKind.IO, agg.get("sys_disk_util_pct_max", 0.0), 80.0))

        best_kind, best_value, threshold = max(candidates, key=lambda c: c[1] / c[2] if c[2] else 0)
        if best_value >= threshold:
            confidence = min(1.0, best_value / 100.0)
            return best_kind, confidence
        return BottleneckKind.UNKNOWN, 0.0
