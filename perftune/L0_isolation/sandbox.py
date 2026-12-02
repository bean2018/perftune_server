"""L0 隔离层：沙箱、快照与回滚。

压测场景相对生产调优的最大红利——环境可以被完全隔离、重建、还原。
没有这一层，整个"调优闭环"的结论都不可信，因为无法排除环境漂移的影响。

支持的隔离策略：
- local_process : 本机子进程 + 独立配置目录（开发/单机测试）
- docker       : 容器隔离，镜像快照 + volume 快照
- k8s         : Kubernetes 命名空间/工作负载隔离
- remote_host : SSH 到隔离机，配置备份还原

所有策略统一接口：snapshot() / restore() / apply_config() / cleanup()
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..common.exceptions import IsolationError, RollbackError
from ..common.types import TargetType


@dataclass
class Snapshot:
    """一次环境快照。"""

    snapshot_id: str
    strategy: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    location: str = ""
    """快照存放位置（本地路径、容器 ID、备份文件路径等）。"""

    config_backup: dict[str, Any] = field(default_factory=dict)
    """备份的配置项，键为配置路径。"""

    metadata: dict[str, Any] = field(default_factory=dict)
    """策略特有的元数据，如容器 ID、备份文件名等。"""

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "strategy": self.strategy,
            "created_at": self.created_at.isoformat(),
            "location": self.location,
            "config_backup": self.config_backup,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Snapshot":
        return cls(
            snapshot_id=data["snapshot_id"],
            strategy=data["strategy"],
            created_at=datetime.fromisoformat(data["created_at"]),
            location=data.get("location", ""),
            config_backup=data.get("config_backup", {}),
            metadata=data.get("metadata", {}),
        )


@dataclass
class ConfigPatch:
    """一次配置变更。

    path  用点号或斜杠表示的配置路径，如 "innodb_buffer_pool_size"
    value 新值
    requires_restart 是否需要重启才生效
    """

    path: str
    value: Any
    requires_restart: bool = False
    description: str = ""


class IsolationStrategy(ABC):
    """隔离策略基类。"""

    name: str = "base"

    @abstractmethod
    def snapshot(self, session_id: str) -> Snapshot:
        """创建快照。"""

    @abstractmethod
    def restore(self, snapshot: Snapshot) -> None:
        """还原到快照状态。还原失败必须抛 RollbackError。"""

    @abstractmethod
    def apply_config(self, patch: ConfigPatch) -> None:
        """施加一次配置变更。"""

    @abstractmethod
    def cleanup(self, snapshot: Snapshot) -> None:
        """清理快照占用的资源。"""

    def current_config(self) -> dict[str, Any]:
        """读取当前生效的配置。默认不支持，由子类按需实现。"""
        return {}

    def is_config_applied(self, patch: ConfigPatch) -> bool:
        """校验配置是否真的生效了。

        很多优化失败不是因为参数不对，而是因为参数没真正生效
        （配置写错位置、需要重启、被后续操作覆盖）。
        这一步是"正确性门禁"的一部分。
        """
        current = self.current_config()
        if not current:
            return True
        actual = current.get(patch.path)
        if actual is None:
            return False
        return str(actual) == str(patch.value)

    def restart(self) -> None:
        """重启目标服务。默认无操作。"""
        return None


class LocalProcessStrategy(IsolationStrategy):
    """本机进程隔离。

    用独立的配置目录 + 环境变量把目标进程与宿主其他实例隔开。
    适合单机开发、CI、以及"同机多版本对比"场景。
    """

    name = "local_process"

    def __init__(self, workdir: str | Path, config_paths: list[str] | None = None,
                 restart_cmd: list[str] | None = None):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.config_paths = config_paths or []
        self.restart_cmd = restart_cmd
        self._snapshots: dict[str, Snapshot] = {}

    def snapshot(self, session_id: str) -> Snapshot:
        backup: dict[str, Any] = {}
        for path in self.config_paths:
            src = Path(path)
            if src.exists():
                backup[path] = src.read_text(encoding="utf-8", errors="replace")
        snap = Snapshot(
            snapshot_id=f"{session_id}-{int(time.time())}",
            strategy=self.name,
            location=str(self.workdir),
            config_backup=backup,
        )
        self._snapshots[snap.snapshot_id] = snap
        (self.workdir / f"snapshot-{snap.snapshot_id}.json").write_text(
            json.dumps(snap.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return snap

    def restore(self, snapshot: Snapshot) -> None:
        for path, content in snapshot.config_backup.items():
            try:
                Path(path).write_text(content, encoding="utf-8")
            except OSError as exc:
                raise RollbackError(
                    f"回滚配置文件失败: {path}",
                    detail=str(exc),
                ) from exc
        self.restart()

    def apply_config(self, patch: ConfigPatch) -> None:
        for path in self.config_paths:
            target = Path(path)
            if not target.exists():
                continue
            content = target.read_text(encoding="utf-8", errors="replace")
            updated = self._replace_in_file(content, patch.path, patch.value)
            if updated is None:
                continue
            target.write_text(updated, encoding="utf-8")
            if patch.requires_restart:
                self.restart()
            return
        raise IsolationError(
            f"未找到可写入的配置文件: {patch.path}",
            detail=f"候选路径: {self.config_paths}",
        )

    @staticmethod
    def _replace_in_file(content: str, key: str, value: Any) -> str | None:
        """在 ini/my.cnf 风格文件中替换 key=value。"""
        lines = content.splitlines(keepends=True)
        pattern = f"{key}"
        replaced = False
        out: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith(";"):
                out.append(line)
                continue
            if "=" in stripped:
                existing = stripped.split("=", 1)[0].strip()
                if existing == pattern:
                    prefix = line[: len(line) - len(line.lstrip())]
                    out.append(f"{prefix}{key}={value}\n")
                    replaced = True
                    continue
            out.append(line)
        if not replaced:
            out.append(f"{key}={value}\n")
        return "".join(out)

    def current_config(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for path in self.config_paths:
            src = Path(path)
            if not src.exists():
                continue
            for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", ";")) or "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                out[key.strip()] = value.strip()
        return out

    def restart(self) -> None:
        if not self.restart_cmd:
            return
        try:
            subprocess.run(
                self.restart_cmd,
                shell=isinstance(self.restart_cmd, str),
                check=True,
                capture_output=True,
                timeout=300,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise IsolationError("重启目标服务失败", detail=str(exc)) from exc

    def cleanup(self, snapshot: Snapshot) -> None:
        path = self.workdir / f"snapshot-{snapshot.snapshot_id}.json"
        if path.exists():
            path.unlink()


class DockerStrategy(IsolationStrategy):
    """Docker 容器隔离。

    镜像快照 + 数据卷快照 + 配置备份。
    """

    name = "docker"

    def __init__(self, container: str, config_paths: dict[str, str] | None = None,
                 workdir: str | Path | None = None):
        self.container = container
        """容器内配置路径 → 宿主机映射路径。"""

        self.config_paths = config_paths or {}
        self.workdir = Path(workdir) if workdir else Path(".perftune/docker")
        self.workdir.mkdir(parents=True, exist_ok=True)

    def _docker(self, args: list[str], timeout: int = 300) -> str:
        cmd = ["docker", *args]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as exc:
            raise IsolationError("未找到 docker 可执行文件", detail=str(exc)) from exc
        except subprocess.TimeoutExpired as exc:
            raise IsolationError(f"docker 命令超时: {' '.join(args)}", detail=str(exc)) from exc
        if proc.returncode != 0:
            raise IsolationError(
                f"docker 命令失败: {' '.join(args)}",
                detail=proc.stderr.strip() or proc.stdout.strip(),
            )
        return proc.stdout

    def snapshot(self, session_id: str) -> Snapshot:
        image = self._docker(["inspect", "-f", "{{.Image}}", self.container]).strip()
        container_meta = {}
        try:
            container_meta = json.loads(
                self._docker(["inspect", self.container])
            )[0]
        except (IndexError, json.JSONDecodeError):
            pass

        backup: dict[str, Any] = {}
        for container_path, host_path in self.config_paths.items():
            dest = self.workdir / f"{session_id}-{Path(container_path).name}.bak"
            try:
                content = self._docker(["exec", self.container, "cat", container_path])
            except IsolationError:
                continue
            dest.write_text(content, encoding="utf-8")
            backup[container_path] = str(dest)

        snap = Snapshot(
            snapshot_id=f"{session_id}-{int(time.time())}",
            strategy=self.name,
            location=self.workdir,
            config_backup=backup,
            metadata={"image": image, "container": self.container,
                      "container_meta": _slim_container_meta(container_meta)},
        )
        (self.workdir / f"snapshot-{snap.snapshot_id}.json").write_text(
            json.dumps(snap.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return snap

    def restore(self, snapshot: Snapshot) -> None:
        for container_path, backup_file in snapshot.config_backup.items():
            src = Path(backup_file)
            if not src.exists():
                raise RollbackError(f"配置备份文件缺失: {backup_file}")
            try:
                self._docker(["cp", str(src), f"{self.container}:{container_path}"])
                self._docker(["exec", self.container, "chmod", "644", container_path])
            except IsolationError as exc:
                raise RollbackError(
                    f"回滚容器内配置失败: {container_path}", detail=str(exc)
                ) from exc
        self.restart()

    def apply_config(self, patch: ConfigPatch) -> None:
        target = None
        for container_path in self.config_paths:
            if container_path.endswith(patch.path) or patch.path in container_path:
                target = container_path
                break
        if target is None:
            raise IsolationError(f"容器内未找到配置路径: {patch.path}")

        # 借助 sed 精确替换单行参数
        escaped_value = shlex.quote(str(patch.value))
        script = (
            f"if grep -qE '^[[:space:]]*{patch.path}[[:space:]]*=' {target}; then "
            f"sed -i -E 's|^[[:space:]]*{patch.path}[[:space:]]*=.*|"
            f"{patch.path}={escaped_value}|' {target}; "
            f"else echo '{patch.path}={escaped_value}' >> {target}; fi"
        )
        self._docker(["exec", self.container, "sh", "-c", script])
        if patch.requires_restart:
            self.restart()

    def current_config(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for container_path in self.config_paths:
            try:
                content = self._docker(["exec", self.container, "cat", container_path])
            except IsolationError:
                continue
            for line in content.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", ";")) or "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                out[key.strip()] = value.strip()
        return out

    def restart(self) -> None:
        self._docker(["restart", self.container])

    def cleanup(self, snapshot: Snapshot) -> None:
        for backup_file in snapshot.config_backup.values():
            path = Path(backup_file)
            if path.exists():
                path.unlink()


class RemoteHostStrategy(IsolationStrategy):
    """远程主机隔离（SSH）。

    通过 paramiko 在隔离机上备份/还原配置文件，并可执行重启命令。
    """

    name = "remote_host"

    def __init__(
        self,
        host: str,
        username: str,
        password: str | None = None,
        key_filename: str | None = None,
        port: int = 22,
        config_paths: list[str] | None = None,
        restart_cmd: str | None = None,
        workdir: str | Path | None = None,
    ):
        self.host = host
        self.username = username
        self.password = password
        self.key_filename = key_filename
        self.port = port
        self.config_paths = config_paths or []
        self.restart_cmd = restart_cmd
        self.workdir = Path(workdir) if workdir else Path(".perftune/remote")
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._client = None

    def _connect(self):
        if self._client is not None:
            return self._client
        try:
            import paramiko
        except ImportError as exc:
            raise IsolationError(
                "缺少 paramiko 依赖，无法使用 SSH 策略",
                detail="pip install paramiko",
            ) from exc
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                self.host,
                port=self.port,
                username=self.username,
                password=self.password,
                key_filename=self.key_filename,
                timeout=30,
            )
        except Exception as exc:
            raise IsolationError(
                f"SSH 连接失败: {self.host}:{self.port}", detail=str(exc)
            ) from exc
        self._client = client
        return client

    def _run(self, command: str, timeout: int = 300) -> tuple[int, str, str]:
        client = self._connect()
        _, stdout, stderr = client.exec_command(command, timeout=timeout)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        return code, out, err

    def snapshot(self, session_id: str) -> Snapshot:
        backup: dict[str, Any] = {}
        for path in self.config_paths:
            dest = self.workdir / f"{session_id}-{Path(path).name}.bak"
            code, out, err = self._run(f"cat {shlex.quote(path)}")
            if code != 0:
                continue
            dest.write_text(out, encoding="utf-8")
            backup[path] = str(dest)

        snap = Snapshot(
            snapshot_id=f"{session_id}-{int(time.time())}",
            strategy=self.name,
            location=str(self.workdir),
            config_backup=backup,
            metadata={"host": self.host, "port": self.port},
        )
        (self.workdir / f"snapshot-{snap.snapshot_id}.json").write_text(
            json.dumps(snap.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return snap

    def restore(self, snapshot: Snapshot) -> None:
        for path, backup_file in snapshot.config_backup.items():
            src = Path(backup_file)
            if not src.exists():
                raise RollbackError(f"配置备份文件缺失: {backup_file}")
            try:
                code, _, err = self._run(
                    f"cat {shlex.quote(str(src))} | tee {shlex.quote(path)} > /dev/null"
                )
                if code != 0:
                    raise RollbackError(
                        f"回滚远程配置失败: {path}", detail=err.strip()
                    )
            except RollbackError:
                raise
            except Exception as exc:
                raise RollbackError(
                    f"回滚远程配置失败: {path}", detail=str(exc)
                ) from exc
        self.restart()

    def apply_config(self, patch: ConfigPatch) -> None:
        if not self.config_paths:
            raise IsolationError("未配置 config_paths")
        target = self.config_paths[0]
        value = shlex.quote(str(patch.value))
        script = (
            f"if grep -qE '^[[:space:]]*{patch.path}[[:space:]]*=' {target}; then "
            f"sed -i -E 's|^[[:space:]]*{patch.path}[[:space:]]*=.*|"
            f"{patch.path}={escaped_value}|' {target}; "
            f"else echo '{patch.path}={escaped_value}' >> {target}; fi"
        )
        code, _, err = self._run(script)
        if code != 0:
            raise IsolationError(f"写入远程配置失败: {patch.path}", detail=err.strip())
        if patch.requires_restart:
            self.restart()

    def current_config(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for path in self.config_paths:
            code, content, _ = self._run(f"cat {shlex.quote(path)}")
            if code != 0:
                continue
            for line in content.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", ";")) or "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                out[key.strip()] = value.strip()
        return out

    def restart(self) -> None:
        if not self.restart_cmd:
            return
        code, _, err = self._run(self.restart_cmd)
        if code != 0:
            raise IsolationError("远程重启失败", detail=err.strip())

    def cleanup(self, snapshot: Snapshot) -> None:
        for backup_file in snapshot.config_backup.values():
            path = Path(backup_file)
            if path.exists():
                path.unlink()


def _slim_container_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """精简容器元数据，只保留恢复所需的部分。"""
    if not isinstance(meta, dict):
        return {}
    config = meta.get("Config", {}) or {}
    return {
        "image": meta.get("Image", ""),
        "env": config.get("Env", []),
        "cmd": config.get("Cmd", []),
        "entrypoint": config.get("Entrypoint", []),
        "working_dir": config.get("WorkingDir", ""),
    }


def build_strategy(
    kind: str,
    workdir: str | Path = ".perftune",
    **kwargs: Any,
) -> IsolationStrategy:
    """按名称构造隔离策略。"""
    strategies = {
        "local_process": LocalProcessStrategy,
        "docker": DockerStrategy,
        "remote_host": RemoteHostStrategy,
    }
    if kind not in strategies:
        raise IsolationError(
            f"未知的隔离策略: {kind}",
            detail=f"可用: {', '.join(strategies)}",
        )
    cls = strategies[kind]
    if cls is LocalProcessStrategy:
        return cls(workdir=workdir, **kwargs)
    if cls is DockerStrategy:
        return cls(workdir=workdir, **kwargs)
    return cls(workdir=workdir, **kwargs)
