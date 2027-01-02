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


@pytest.mark.parametrize("quit_at", ["model", "compose", "ready"])
def test_dock_cleanup_and_readiness(monkeypatch, tmp_path, quit_at):
    import io
    from argparse import Namespace

    status = io.StringIO()
    config = {"services": {"odysseus": {"ports": [{"target": 7000, "published": "7123"}]},
                           "chromadb": {}, "ntfy": {}}}

    def output(*command):
        if "config" in command:
            return hybrid.json.dumps(config)
        if "images" in command:
            return "fixture"
        return "ntfy" if "--services" in command else ""

    def wait(seconds):
        if seconds:
            raise hybrid.DockClosed

    def start(command, wait):
        if quit_at == "compose":
            raise hybrid.DockClosed

    monkeypatch.setattr(hybrid, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hybrid.os, "environ", {})
    monkeypatch.setattr(hybrid.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hybrid.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hybrid, "snapshot", lambda model: tmp_path)
    monkeypatch.setattr(hybrid, "output", output)
    monkeypatch.setattr(hybrid, "start_command", start)
    monkeypatch.setattr(hybrid, "listening", lambda port: port == 8765)
    monkeypatch.setattr(hybrid, "ready", lambda port, model: quit_at != "model")
    monkeypatch.setattr(hybrid, "fetch", lambda *args: {"status": "healthy"})
    monkeypatch.setattr(hybrid, "check_network", lambda model: None)
    monkeypatch.setattr(hybrid.webbrowser, "open", lambda url: pytest.fail("Unexpected browser"))
    monkeypatch.setattr(hybrid.subprocess, "call", Mock(return_value=0))
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(hybrid.subprocess, "Popen", Mock(return_value=child))
    stop = Mock()
    monkeypatch.setattr(hybrid, "stop_child", stop)
    run = Mock()
    monkeypatch.setattr(hybrid.subprocess, "run", run)
    with pytest.raises(hybrid.DockClosed):
        hybrid.launch(Namespace(build=False, detach=False, no_open=True), wait, status)
    stop.assert_called_once_with(child)
    assert status.getvalue() == ("READY http://127.0.0.1:7123\n" if quit_at == "ready" else "")
    expected = {"model": [], "compose": ["chromadb"], "ready": ["odysseus", "chromadb"]}
    assert [call.args[0] for call in run.call_args_list] == [
        [*hybrid.COMPOSE, "stop", name] for name in expected[quit_at]
    ]


def test_dock_pipe_closure_ends_wait(monkeypatch):
    import os

    read, write = os.pipe()
    with os.fdopen(read) as control:
        monkeypatch.setattr(hybrid.sys, "stdin", control)
        with os.fdopen(write, "w"):
            hybrid.dock_wait(0)
        with pytest.raises(hybrid.DockClosed):
            hybrid.dock_wait(0)
