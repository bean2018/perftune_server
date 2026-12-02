"""L1 执行层：压测引擎抽象。

每个引擎负责：
1. 构造命令
2. 执行
3. 解析输出为标准化的 Measurement（含多次采样）

关键设计：引擎不关心"优化"这件事，只负责"给我一个可信的测量"。
可信的前提是：采样次数足够、结果解析准确、失败可见。
"""

from __future__ import annotations

import re
import shlex
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...common.exceptions import ExecutionError
from ...common.types import EngineType, Measurement


@dataclass
class LoadTestSpec:
    """一次压测的规格描述。"""

    engine: EngineType
    target: str
    """被压测的目标（DSN、URL、HTTP 端点、作业名等）。"""

    duration_sec: int = 60
    warmup_sec: int = 10
    threads: int = 16
    concurrency: int = 16
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    workdir: str | Path | None = None
    output_file: str | Path | None = None
    """原始结果落盘位置，便于事后复算。"""

    data_scale: str = ""
    """数据规模描述，如 "10GB" / "SF100"。"""

    table: str = ""
    """ClickBench 等需要的表名。"""

    queries: list[str] = field(default_factory=list)
    """ClickBench 等需要的查询列表。"""

    labels: dict[str, str] = field(default_factory=dict)
    """附加标签，用于把测量与配置关联起来。"""


class LoadEngine(ABC):
    """压测引擎基类。"""

    engine_type: EngineType = EngineType.CUSTOM
    name: str = "custom"
    """命令行可执行名，用于探测是否可用。"""

    def __init__(self, binary: str | None = None, timeout: int = 3600):
        self.binary = binary or self.name
        self.timeout = timeout

    # ---------- 能力探测 ----------

    def is_available(self) -> bool:
        """检查引擎是否可用。"""
        try:
            proc = subprocess.run(
                [self.binary, "--version"],
                capture_output=True,
                timeout=15,
            )
            return proc.returncode == 0
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return False

    def version(self) -> str:
        try:
            proc = subprocess.run(
                [self.binary, "--version"], capture_output=True, text=True, timeout=15
            )
            return (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr) else ""
        except Exception:
            return ""

    # ---------- 核心接口 ----------

    @abstractmethod
    def build_command(self, spec: LoadTestSpec) -> list[str]:
        """构造执行命令。"""

    @abstractmethod
    def parse_output(self, stdout: str, stderr: str, spec: LoadTestSpec) -> dict[str, float]:
        """解析输出为指标字典。"""

    def run(self, spec: LoadTestSpec, run_id: str = "") -> Measurement:
        """执行一次压测。"""
        run_id = run_id or f"run-{int(time.time() * 1000)}"
        command = self.build_command(spec)
        started = time.time()

        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=self._build_env(spec),
                cwd=str(spec.workdir) if spec.workdir else None,
            )
            stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as exc:
            return Measurement(
                run_id=run_id,
                engine=self.engine_type,
                ok=False,
                error=f"压测超时（>{self.timeout}s）",
                stdout_tail=(exc.stdout or b"")[-2000:] if isinstance(exc.stdout, bytes) else str(exc.stdout or "")[-2000:],
                duration_sec=time.time() - started,
                config_snapshot={"command": " ".join(command), "spec": _spec_to_dict(spec)},
            )
        except FileNotFoundError as exc:
            raise ExecutionError(
                f"压测引擎不可用: {self.binary}",
                detail=str(exc),
            ) from exc

        duration = time.time() - started
        metrics: dict[str, float] = {}
        error = ""
        if code != 0:
            error = f"压测进程退出码 {code}"
        else:
            try:
                metrics = self.parse_output(stdout, stderr, spec)
            except Exception as exc:
                error = f"输出解析失败: {exc}"

        if not metrics and not error:
            error = "未能从压测输出中解析出任何指标"

        return Measurement(
            run_id=run_id,
            engine=self.engine_type,
            metrics=metrics,
            samples=metrics,
            config_snapshot={"command": " ".join(command), "spec": _spec_to_dict(spec)},
            duration_sec=duration,
            stdout_tail=stdout[-4000:],
            stderr_tail=stderr[-4000:],
            returncode=code,
            ok=(code == 0 and not error),
            error=error,
        )

    def _build_env(self, spec: LoadTestSpec) -> dict[str, str] | None:
        import os

        env = dict(os.environ)
        env.update(spec.env)
        return env

    # ---------- 通用解析工具 ----------

    @staticmethod
    def extract_number(text: str, pattern: str, group: int = 1) -> float | None:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if not match:
            return None
        try:
            return float(match.group(group).replace(",", "").replace("%", ""))
        except (ValueError, IndexError):
            return None

    @staticmethod
    def extract_percentile(text: str, label: str) -> float | None:
        """从 '95th percentile: 12.34' 这类文本中提取分位数。"""
        pattern = rf"{label}[^0-9]*([0-9]*\.?[0-9]+)"
        return LoadEngine.extract_number(text, pattern)


def _spec_to_dict(spec: LoadTestSpec) -> dict[str, Any]:
    return {
        "engine": spec.engine.value,
        "target": spec.target,
        "duration_sec": spec.duration_sec,
        "warmup_sec": spec.warmup_sec,
        "threads": spec.threads,
        "concurrency": spec.concurrency,
        "extra_args": spec.extra_args,
        "data_scale": spec.data_scale,
        "table": spec.table,
        "queries": spec.queries,
        "labels": spec.labels,
    }
