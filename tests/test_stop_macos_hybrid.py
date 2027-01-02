from unittest.mock import Mock, call

import pytest

from scripts import stop_macos_hybrid as stop


@pytest.mark.parametrize("args,include_support", [
    ([], True), (["--include-support"], True), (["--keep-support"], False),
])
def test_compose_targets_only_requested_services(monkeypatch, args, include_support):
    status = Mock(return_value=0)
    run = Mock()
    monkeypatch.setattr(stop.subprocess, "call", status)
    monkeypatch.setattr(stop.subprocess, "run", run)
    monkeypatch.setattr(stop, "output", lambda *args: "odysseus\nchromadb\nsearxng\nntfy\nother")
    monkeypatch.setattr(stop.sys, "argv", ["stop", *args])
    monkeypatch.setattr(stop, "stop_server", Mock())
    assert stop.main() == 0
    assert status.call_args.args[0] == ["colima", "status"]
    targets = ["odysseus", "chromadb", "searxng", "ntfy"] if include_support else ["odysseus"]
    run.assert_called_once_with([*stop.COMPOSE, "stop", *targets], check=True)


@pytest.fixture
def servers(monkeypatch):
    kill = Mock()
    monkeypatch.setattr(stop.os, "kill", kill)
    monkeypatch.setattr(stop, "listening", Mock(side_effect=[True, False, True, False]))
    monkeypatch.setattr(stop, "listener", lambda port: {
        8000: (4201, "python scripts/mlx_vlm_server.py"),
        8765: (4202, "python bin/jeff-serve"),
    }[port])
    monkeypatch.setattr(stop, "fetch", lambda port, path: {
        8000: {"data": [{"id": stop.DEFAULT_MODEL}]},
        8765: {"adapters": {"ajax-router": {}}},
    }[port])
    return kill


def test_stops_verified_servers_even_if_colima_is_off(monkeypatch, servers):
    monkeypatch.setattr(stop.sys, "argv", ["stop"])
    monkeypatch.setattr(stop.subprocess, "call", Mock(return_value=1))
    assert stop.main() == 0
    assert servers.call_args_list == [call(4201, stop.signal.SIGTERM), call(4202, stop.signal.SIGTERM)]


def test_dry_run_and_already_stopped_send_no_signals(servers):
    stop.stop_server("Ajax", 8000, True)
    stop.stop_server("Ajax", 8000, False)
    servers.assert_not_called()


def test_refuses_replaced_listener(monkeypatch, servers):
    monkeypatch.setattr(stop, "listener", Mock(side_effect=[
        (4201, "first mlx_vlm_server.py"), (4201, "second mlx_vlm_server.py"),
    ]))
    with pytest.raises(RuntimeError, match="Unverified"):
        stop.stop_server("Ajax", 8000, False)
    servers.assert_not_called()


def test_refuses_unrelated_model(monkeypatch, servers):
    monkeypatch.setattr(stop, "fetch", lambda *args: {"data": [{"id": "other"}]})
    with pytest.raises(RuntimeError, match="Unverified"):
        stop.stop_server("Ajax", 8000, False)
    servers.assert_not_called()


def test_foreground_launcher_stops_server_during_verification(monkeypatch, servers):
    monkeypatch.setattr(stop.sys, "argv", ["stop"])
    monkeypatch.setattr(stop, "stop_compose", Mock())
    monkeypatch.setattr(stop, "listening", Mock(side_effect=[True, False, False]))
    monkeypatch.setattr(stop, "listener", Mock(side_effect=ProcessLookupError))
    assert stop.main() == 0
    servers.assert_not_called()
