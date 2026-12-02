"""SysBench 引擎。

sysbench 的标准输出格式（1.0+）：
    Throughput:
        12.34 events per second
    Latency (ms):
         95th percentile: 123.45
         99th percentile: 234.56
    Errors:
        0.0 / 1000

sysbench 1.0 的格式与 0.4/0.5 有差异，这里做了兼容处理。
"""

from __future__ import annotations

import re

from ...common.types import EngineType
from .base import LoadEngine, LoadTestSpec


class SysbenchEngine(LoadEngine):
    engine_type = EngineType.SYSBENCH
    name = "sysbench"

    def build_command(self, spec: LoadTestSpec) -> list[str]:
        args = [
            self.binary,
            spec.extra_args[0] if spec.extra_args else "oltp_read_write",
            "--db-driver=mysql",
            f"--tables={spec.table or 'sbtest'}",
            f"--table-size={spec.data_scale or '800000'}",
            f"--threads={spec.threads}",
            "--events=0",
            "--time=0",
            f"--report-interval=0",
            "--db-uri=" + spec.target,
        ]
        if spec.duration_sec:
            args.append(f"--time={spec.duration_sec}")
        args.extend(spec.extra_args[1:] if spec.extra_args else [])
        return args

    def parse_output(self, stdout: str, stderr: str, spec: LoadTestSpec) -> dict[str, float]:
        metrics: dict[str, float] = {}

        # sysbench 1.0: "throughput: 1234.56 events per second"
        tps = self.extract_number(stdout, r"throughput:\s*([0-9]*\.?[0-9]+)")
        if tps is None:
            # sysbench 0.4/0.5: "1234.56 events per second"
            tps = self.extract_number(stdout, r"([0-9]*\.?[0-9]+)\s+events per second")
        if tps is not None:
            metrics["throughput"] = tps
            metrics["qps"] = tps

        # 延迟分位数
        for label, key in (
            ("50th percentile", "p50_latency_ms"),
            ("90th percentile", "p90_latency_ms"),
            ("95th percentile", "p95_latency_ms"),
            ("99th percentile", "p99_latency_ms"),
        ):
            value = self.extract_percentile(stdout, label)
            if value is not None:
                metrics[key] = value

        # 平均延迟（sysbench 0.5: "total time: ... " 需配合其他字段）
        avg = self.extract_number(
            stdout, r"(?:average|latency)\s*[:=]?\s*([0-9]*\.?[0-9]+)\s*ms"
        )
        if avg is not None and "p50_latency_ms" not in metrics:
            metrics["avg_latency_ms"] = avg

        # 错误率
        errors = self.extract_number(stdout, r"errors:\s*([0-9]*\.?[0-9]+)\s*/\s*[0-9]+")
        if errors is not None:
            metrics["error_count"] = errors
            total = self.extract_number(stdout, r"errors:\s*[0-9]*\.?[0-9]+\s*/\s*([0-9]+)")
            if total:
                metrics["error_rate"] = errors / total * 100.0

        # 总时长
        elapsed = self.extract_number(stdout, r"total time:\s*([0-9]*\.?[0-9]+)")
        if elapsed is not None:
            metrics["elapsed_sec"] = elapsed

        # 事务数
        total_events = self.extract_number(stdout, r"total number of events:\s*([0-9]+)")
        if total_events is not None:
            metrics["total_events"] = total_events

        # 读写请求数
        for key, pattern in (
            ("read_requests", r"read requests:\s*([0-9]+)"),
            ("write_requests", r"write requests:\s*([0-9]+)"),
            ("other_requests", r"other requests:\s*([0-9]+)"),
        ):
            value = self.extract_number(stdout, pattern)
            if value is not None:
                metrics[key] = value

        return metrics
