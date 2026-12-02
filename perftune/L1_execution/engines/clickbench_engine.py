"""ClickBench 引擎。

ClickBench 的标准输出是 JSON（每行一个查询的结果）：
    {"system": "ClickHouse", "version": "24.3", "machine": "c7a.metal-48xl",
     "queries": [{"result": 1, "load_time": 0.123, "total_time": 0.123, "query": "...", "result_path": "..."}]}

关键点：ClickBench 的指标是**单查询的 load_time**，噪声可以高达 54%，
所以必须多次运行取中位数，绝不能用单次结果。
"""

from __future__ import annotations

import json

from ...common.types import EngineType
from .base import LoadEngine, LoadTestSpec


class ClickBenchEngine(LoadEngine):
    engine_type = EngineType.CLICKBENCH
    name = "clickhouse-local"

    def build_command(self, spec: LoadTestSpec) -> list[str]:
        # ClickBench 通常通过 clickhouse-local 跑单条查询
        args = [
            self.binary,
            "--multiquery",
            f"--queries-file={spec.output_file or 'queries.sql'}",
        ]
        args.extend(spec.extra_args)
        return args

    def parse_output(self, stdout: str, stderr: str, spec: LoadTestSpec) -> dict[str, float]:
        metrics: dict[str, float] = {}
        load_times: list[float] = []

        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue

            queries = payload.get("queries", [])
            for query_result in queries:
                load_time = query_result.get("load_time")
                if isinstance(load_time, (int, float)):
                    load_times.append(float(load_time))

        if load_times:
            total = sum(load_times)
            metrics["total_load_time_sec"] = total
            metrics["avg_query_load_time_sec"] = total / len(load_times)
            metrics["query_count"] = float(len(load_times))
            # 归一化的吞吐指标：查询数 / 总时间，越大越好
            if total > 0:
                metrics["throughput"] = len(load_times) / total
                metrics["qps"] = metrics["throughput"]

        # 有些版本直接输出汇总 JSON
        if not metrics:
            for line in stdout.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "result" in payload and "load_time" in payload:
                    lt = payload["load_time"]
                    if isinstance(lt, (int, float)):
                        metrics["avg_query_load_time_sec"] = float(lt)
                        metrics["throughput"] = 1.0 / lt if lt > 0 else 0.0
                        metrics["qps"] = metrics["throughput"]

        # 结果校验：ClickBench 输出的 result 字段若非 1 表示查询结果错误
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            for query_result in payload.get("queries", []):
                result = query_result.get("result")
                if result not in (1, "1", None):
                    metrics["result_errors"] = metrics.get("result_errors", 0.0) + 1

        return metrics
