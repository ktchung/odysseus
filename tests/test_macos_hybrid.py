from contextlib import ExitStack
from unittest.mock import Mock

import pytest

from scripts import macos_hybrid as hybrid


def test_snapshot_uses_main_and_checks_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--fixture--Ajax"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text("revision\n")
    folder = repo / "snapshots/revision"
    for name in ("model.safetensors", "router/ajax-router/adapter_model.safetensors"):
        item = folder / name
        item.parent.mkdir(parents=True, exist_ok=True)
        item.touch()
    with pytest.raises(RuntimeError, match="adapter_config"):
        hybrid.snapshot("fixture/Ajax")
    (folder / "ajax-adapter").mkdir()
    (folder / "ajax-adapter/adapter_config.json").touch()
    assert hybrid.snapshot("fixture/Ajax") == folder


def test_reuse_only_matching_services(monkeypatch):
    monkeypatch.setattr(hybrid, "listening", lambda port: True)
    monkeypatch.setattr(hybrid, "fetch", lambda port, path: {
        8000: {"data": [{"id": "Ajax", "loaded": True}]},
        8765: {"status": "ready", "adapters": {"ajax-router": {}}},
    }[port])
    stop = Mock()
    monkeypatch.setattr(hybrid, "stop_child", stop)
    with ExitStack() as stack:
        for port in (8000, 8765):
            assert hybrid.serve(stack, port, "Ajax", []) is None
        with pytest.raises(RuntimeError, match="busy"):
            hybrid.serve(stack, 8000, "Different", [])
    stop.assert_not_called()


def test_cleanup_on_failed_launch(monkeypatch):
    child = Mock()
    child.poll.return_value = 1
    stop = Mock()
    monkeypatch.setattr(hybrid, "listening", lambda port: False)
    monkeypatch.setattr(hybrid.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(hybrid, "stop_child", stop)
    with pytest.raises(RuntimeError, match="exited"), ExitStack() as stack:
        hybrid.serve(stack, 8000, "Ajax", ["fixture.py"])
    stop.assert_called_once_with(child)


def test_detach_cannot_orphan_a_new_server(monkeypatch):
    monkeypatch.setattr(hybrid, "listening", lambda port: False)
    spawn = Mock()
    monkeypatch.setattr(hybrid.subprocess, "Popen", spawn)
    with pytest.raises(RuntimeError, match="--detach"), ExitStack() as stack:
        hybrid.serve(stack, 8000, "Ajax", [], reuse_only=True)
    spawn.assert_not_called()
