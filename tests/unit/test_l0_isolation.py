"""L0 隔离层测试：快照、配置变更、回滚。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from perftune.common.exceptions import IsolationError, RollbackError
from perftune.L0_isolation.rollback import RollbackManager
from perftune.L0_isolation.sandbox import (
    ConfigPatch,
    DockerStrategy,
    LocalProcessStrategy,
    build_strategy,
)


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "my.cnf"
    path.write_text(
        "[mysqld]\n"
        "innodb_buffer_pool_size=134217728\n"
        "max_connections=151\n"
        "# innodb_log_buffer_size=16777216\n",
        encoding="utf-8",
    )
    return path


class TestLocalProcessStrategy:
    def test_snapshot_captures_config(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        snap = strategy.snapshot("sess1")
        assert str(config_file) in snap.config_backup
        assert "134217728" in snap.config_backup[str(config_file)]

    def test_apply_config_replaces_existing(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        strategy.apply_config(ConfigPatch(path="max_connections", value=500))
        content = config_file.read_text(encoding="utf-8")
        assert "max_connections=500" in content
        assert "max_connections=151" not in content

    def test_apply_config_appends_new(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        strategy.apply_config(ConfigPatch(path="innodb_io_capacity", value=2000))
        content = config_file.read_text(encoding="utf-8")
        assert "innodb_io_capacity=2000" in content

    def test_commented_line_not_matched(self, config_file: Path, tmp_path: Path):
        """注释掉的参数不应被当作已存在项——避免写出重复键。"""
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        strategy.apply_config(ConfigPatch(path="innodb_log_buffer_size", value=999))
        content = config_file.read_text(encoding="utf-8")
        assert content.count("innodb_log_buffer_size") == 2  # 1 个注释 + 1 个新写入
        assert "innodb_log_buffer_size=999" in content

    def test_restore_reverts_changes(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        snap = strategy.snapshot("sess1")
        strategy.apply_config(ConfigPatch(path="max_connections", value=999))
        strategy.restore(snap)
        content = config_file.read_text(encoding="utf-8")
        assert "max_connections=151" in content
        assert "max_connections=999" not in content

    def test_current_config_parses(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        current = strategy.current_config()
        assert current["max_connections"] == "151"
        assert current["innodb_buffer_pool_size"] == "134217728"

    def test_is_config_applied(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        strategy.apply_config(ConfigPatch(path="max_connections", value=300))
        assert strategy.is_config_applied(ConfigPatch(path="max_connections", value=300)) is True
        assert strategy.is_config_applied(ConfigPatch(path="max_connections", value=999)) is False


class TestRollbackManager:
    def test_apply_creates_snapshot_before_change(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        mgr = RollbackManager(strategy, state_dir=tmp_path / "state")
        mgr.begin_session("sess1")
        record = mgr.apply([ConfigPatch(path="max_connections", value=500)], reason="test")
        assert record.status == "applied"
        assert len(mgr.history) == 1
        assert record.snapshot is not None

    def test_rollback_to_baseline(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        mgr = RollbackManager(strategy, state_dir=tmp_path / "state")
        mgr.begin_session("sess1")
        mgr.apply([ConfigPatch(path="max_connections", value=500)], reason="test")
        assert "max_connections=500" in config_file.read_text(encoding="utf-8")
        mgr.rollback_to("baseline")
        assert "max_connections=151" in config_file.read_text(encoding="utf-8")

    def test_verify_detects_unapplied(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        mgr = RollbackManager(strategy, state_dir=tmp_path / "state")
        mgr.begin_session("sess1")
        mgr.apply([ConfigPatch(path="max_connections", value=500)], reason="test")
        ok, not_applied = mgr.verify([ConfigPatch(path="max_connections", value=999)])
        assert ok is False
        assert "max_connections" in not_applied

    def test_verify_passes_when_applied(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        mgr = RollbackManager(strategy, state_dir=tmp_path / "state")
        mgr.begin_session("sess1")
        mgr.apply([ConfigPatch(path="max_connections", value=500)], reason="test")
        ok, not_applied = mgr.verify([ConfigPatch(path="max_connections", value=500)])
        assert ok is True

    def test_diff_computes_changes(self):
        mgr = RollbackManager(LocalProcessStrategy(workdir="/tmp/x"))
        patches = mgr.diff({"a": 1, "b": 2}, {"a": 5, "b": 2, "c": 3})
        paths = {p.path for p in patches}
        assert paths == {"a", "c"}

    def test_state_persistence_roundtrip(self, config_file: Path, tmp_path: Path):
        strategy = LocalProcessStrategy(workdir=tmp_path / "iso", config_paths=[str(config_file)])
        state_dir = tmp_path / "state"
        mgr = RollbackManager(strategy, state_dir=state_dir)
        mgr.begin_session("sess1")
        mgr.apply([ConfigPatch(path="max_connections", value=500)], reason="test")

        restored = RollbackManager(strategy, state_dir=state_dir)
        assert restored.load("sess1") is True
        assert len(restored.history) == 1
        assert restored.history[0].patches[0].value == 500

    def test_apply_empty_patches_raises(self, tmp_path: Path):
        mgr = RollbackManager(LocalProcessStrategy(workdir=tmp_path / "iso"), state_dir=tmp_path / "s")
        mgr.begin_session("s")
        with pytest.raises(IsolationError):
            mgr.apply([])

    def test_unknown_rollback_target_raises(self, tmp_path: Path):
        mgr = RollbackManager(LocalProcessStrategy(workdir=tmp_path / "iso"), state_dir=tmp_path / "s")
        mgr.begin_session("s")
        with pytest.raises(RollbackError):
            mgr.rollback_to("nonexistent")


class TestStrategyFactory:
    def test_build_local_process(self, tmp_path: Path):
        strategy = build_strategy("local_process", workdir=tmp_path)
        assert isinstance(strategy, LocalProcessStrategy)

    def test_unknown_strategy_raises(self, tmp_path: Path):
        with pytest.raises(IsolationError):
            build_strategy("unknown", workdir=tmp_path)
