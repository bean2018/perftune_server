"""数据库内部指标采集。

对应 OtterTune 的 Workload Characterization 组件：
- 采集 DBMS 内部运行时指标（而非只看外部吞吐）
- 聚类去冗余（高度相关的指标只保留代表）
- 这些指标用于刻画负载特征，进而指导旋钮选择

各数据库的指标口径不同，这里按引擎分别实现。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from ...common.types import TargetType


@dataclass
class DBMetrics:
    """数据库内部指标快照。"""

    timestamp: float
    engine: TargetType
    metrics: dict[str, float] = field(default_factory=dict)
    ok: bool = True
    error: str = ""
    raw: str = ""

    def feature_vector(self) -> dict[str, float]:
        """提取负载特征向量——用于旋钮选择的输入。

        只保留能刻画负载"形状"的指标：读写比、聚合比率、并发度等。
        """
        keys = (
            "read_ratio", "write_ratio", "other_ratio",
            "aggregation_ratio", "join_ratio", "scan_ratio",
            "concurrency", "table_count", "index_count",
            "buffer_hit_ratio", "tmp_table_ratio",
        )
        return {k: self.metrics[k] for k in keys if k in self.metrics}

    def workload_signature(self) -> str:
        """生成负载签名字符串，喂给 LLM 做旋钮选择。"""
        features = self.feature_vector()
        if not features:
            return "未采集到负载特征"
        parts = []
        for key, value in sorted(features.items()):
            parts.append(f"{key}={value:.3f}")
        return ", ".join(parts)


class DBMetricCollector:
    """数据库内部指标采集基类。"""

    def __init__(self, engine: TargetType = TargetType.MYSQL):
        self.engine = engine

    def collect(self, conn) -> DBMetrics:
        raise NotImplementedError


class MySQLMetricCollector(DBMetricCollector):
    """MySQL / TiDB / OceanBase(MySQL 模式) 指标采集。

    基于 SHOW GLOBAL STATUS 和 information_schema。
    """

    GLOBAL_STATUS_QUERIES = [
        "Questions",
        "Queries",
        "Threads_connected",
        "Threads_running",
        "Innodb_buffer_pool_read_requests",
        "Innodb_buffer_pool_reads",
        "Innodb_buffer_pool_pages_data",
        "Innodb_buffer_pool_pages_free",
        "Innodb_data_reads",
        "Innodb_data_writes",
        "Innodb_rows_read",
        "Innodb_rows_inserted",
        "Innodb_rows_updated",
        "Innodb_rows_deleted",
        "Created_tmp_disk_tables",
        "Created_tmp_tables",
        "Sort_merge_passes",
        "Sort_rows",
        "Select_full_join",
        "Select_scan",
        "Handler_read_next",
        "Handler_read_rnd_next",
        "Key_reads",
        "Key_read_requests",
        "Com_select",
        "Com_insert",
        "Com_update",
        "Com_delete",
        "Open_files",
        "Opened_tables",
        "Connection_errors_max_connections",
        "Table_locks_waited",
        "Innodb_row_lock_waits",
        "Innodb_row_lock_time",
    ]

    def collect(self, conn) -> DBMetrics:
        metrics = DBMetrics(timestamp=time.time(), engine=self.engine)
        try:
            with conn.cursor() as cursor:
                cursor.execute("SHOW GLOBAL STATUS")
                rows = cursor.fetchall()
                status: dict[str, Any] = {}
                for row in rows:
                    if isinstance(row, dict):
                        key = row.get("Variable_name")
                        value = row.get("Value")
                    else:
                        key, value = row[0], row[1]
                    status[str(key)] = value

                for name in self.GLOBAL_STATUS_QUERIES:
                    if name in status:
                        value = _to_float(status[name])
                        if value is not None:
                            metrics.metrics[_snake(name)] = value

                # 派生指标
                self._derive(metrics, status)

                # 表与索引统计
                cursor.execute(
                    "SELECT COUNT(*) FROM information_schema.TABLES "
                    "WHERE TABLE_SCHEMA = DATABASE()"
                )
                row = cursor.fetchone()
                if row:
                    metrics.metrics["table_count"] = float(row[0])

                cursor.execute(
                    "SELECT COUNT(*) FROM information_schema.STATISTICS "
                    "WHERE TABLE_SCHEMA = DATABASE()"
                )
                row = cursor.fetchone()
                if row:
                    metrics.metrics["index_count"] = float(row[0])

        except Exception as exc:
            metrics.ok = False
            metrics.error = str(exc)
        return metrics

    def _derive(self, metrics: DBMetrics, status: dict[str, Any]) -> None:
        """派生负载特征。"""
        questions = _to_float(status.get("Questions", 0)) or 0.0
        com_select = _to_float(status.get("Com_select", 0)) or 0.0
        com_insert = _to_float(status.get("Com_insert", 0)) or 0.0
        com_update = _to_float(status.get("Com_update", 0)) or 0.0
        com_delete = _to_float(status.get("Com_delete", 0)) or 0.0

        total_ops = com_select + com_insert + com_update + com_delete
        if total_ops > 0:
            metrics.metrics["read_ratio"] = com_select / total_ops
            metrics.metrics["write_ratio"] = (com_insert + com_update + com_delete) / total_ops
            metrics.metrics["other_ratio"] = max(0.0, 1.0 - metrics.metrics["read_ratio"] - metrics.metrics["write_ratio"])
            metrics.metrics["concurrency"] = com_select / questions if questions > 0 else 0.0

        # 扫描 vs 索引访问
        handler_next = _to_float(status.get("Handler_read_next", 0)) or 0.0
        handler_rnd = _to_float(status.get("Handler_read_rnd_next", 0)) or 0.0
        total_handler = handler_next + handler_rnd
        if total_handler > 0:
            metrics.metrics["scan_ratio"] = handler_rnd / total_handler
            metrics.metrics["aggregation_ratio"] = handler_next / total_handler

        # 缓冲池命中率
        pool_reads = _to_float(status.get("Innodb_buffer_pool_reads", 0)) or 0.0
        pool_requests = _to_float(status.get("Innodb_buffer_pool_read_requests", 0)) or 0.0
        if pool_requests > 0:
            metrics.metrics["buffer_hit_ratio"] = 1.0 - (pool_reads / pool_requests)

        # 临时表落盘比例
        tmp_disk = _to_float(status.get("Created_tmp_disk_tables", 0)) or 0.0
        tmp_total = _to_float(status.get("Created_tmp_tables", 0)) or 0.0
        if tmp_total > 0:
            metrics.metrics["tmp_table_ratio"] = tmp_disk / tmp_total

        # 锁等待
        row_lock_waits = _to_float(status.get("Innodb_row_lock_waits", 0)) or 0.0
        metrics.metrics["row_lock_waits"] = row_lock_waits
        metrics.metrics["table_locks_waited"] = _to_float(status.get("Table_locks_waited", 0)) or 0.0


class PostgreSQLMetricCollector(DBMetricCollector):
    """PostgreSQL 指标采集。"""

    QUERIES = [
        "xact_commit", "xact_rollback", "tup_returned", "tup_fetched",
        "tup_inserted", "tup_updated", "tup_deleted", "blks_read", "blks_hit",
        "seq_scan", "seq_tup_read", "idx_scan", "idx_tup_fetch",
        "shared_blks_hit", "shared_blks_read", "temp_files", "temp_bytes",
        "deadlocks", "locks_waited", "active_connections",
    ]

    def collect(self, conn) -> DBMetrics:
        metrics = DBMetrics(timestamp=time.time(), engine=self.engine)
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT name, value FROM pg_stat_database "
                    "WHERE datname = current_database()"
                )
                for row in cursor.fetchall():
                    name, value = row[0], row[1]
                    if name in self.QUERIES:
                        metrics.metrics[_snake(name)] = float(value)

                cursor.execute(
                    "SELECT count(*) FROM pg_stat_user_tables"
                )
                row = cursor.fetchone()
                if row:
                    metrics.metrics["table_count"] = float(row[0])

                cursor.execute(
                    "SELECT count(*) FROM pg_indexes WHERE schemaname = 'public'"
                )
                row = cursor.fetchone()
                if row:
                    metrics.metrics["index_count"] = float(row[0])

            self._derive(metrics)
        except Exception as exc:
            metrics.ok = False
            metrics.error = str(exc)
        return metrics

    def _derive(self, metrics: DBMetrics) -> None:
        m = metrics.metrics
        seq_scan = m.get("seq_scan", 0.0)
        idx_scan = m.get("idx_scan", 0.0)
        total_scan = seq_scan + idx_scan
        if total_scan > 0:
            m["scan_ratio"] = seq_scan / total_scan
        if seq_scan > 0:
            m["aggregation_ratio"] = m.get("seq_tup_read", 0.0) / seq_scan
        blks_read = m.get("shared_blks_read", 0.0)
        blks_hit = m.get("shared_blks_hit", 0.0)
        if blks_hit + blks_read > 0:
            m["buffer_hit_ratio"] = blks_hit / (blks_hit + blks_read)


class ClickHouseMetricCollector(DBMetricCollector):
    """ClickHouse / StarRocks / Doris 指标采集。"""

    def collect(self, conn) -> DBMetrics:
        metrics = DBMetrics(timestamp=time.time(), engine=self.engine)
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT metric, value FROM system.events "
                    "WHERE event IN ('Query', 'SelectQuery', 'InsertQuery', "
                    "'Merge', 'Read', 'SelectedRows', 'SelectedBytes')"
                )
                for row in cursor.fetchall():
                    metrics.metrics[_snake(row[0])] = float(row[1])

                cursor.execute("SELECT count() FROM system.tables WHERE database NOT IN ('system','INFORMATION_SCHEMA')")
                row = cursor.fetchone()
                if row:
                    metrics.metrics["table_count"] = float(row[0])

            self._derive(metrics)
        except Exception as exc:
            metrics.ok = False
            metrics.error = str(exc)
        return metrics

    def _derive(self, metrics: DBMetrics) -> None:
        m = metrics.metrics
        query = m.get("query", 0.0)
        select = m.get("select_query", 0.0)
        if query > 0:
            m["read_ratio"] = select / query
            m["write_ratio"] = 1.0 - select / query
        rows = m.get("selected_rows", 0.0)
        read_rows = m.get("read_rows", 0.0)
        if read_rows > 0:
            m["scan_ratio"] = rows / read_rows


def _snake(name: str) -> str:
    """CamelCase → snake_case。"""
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_collector(engine: TargetType) -> DBMetricCollector:
    """按引擎类型获取采集器。"""
    if engine in (TargetType.MYSQL, TargetType.TIDB, TargetType.OCEANBASE):
        return MySQLMetricCollector(engine)
    if engine == TargetType.POSTGRESQL:
        return PostgreSQLMetricCollector(engine)
    if engine in (TargetType.CLICKHOUSE, TargetType.STARROCKS, TargetType.DORIS):
        return ClickHouseMetricCollector(engine)
    return DBMetricCollector(engine)
