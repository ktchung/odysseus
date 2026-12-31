"""A workspace that really lives under the ``/workspace`` alias must still resolve.

Docker installs mount the host folder at ``/workspace``, so a chat's workspace
is often a real directory such as ``/workspace/app``. ``FilesystemResource.resolve``
used to rewrite *every* ``/workspace/...`` selector as an alias, turning the
real path ``/workspace/app`` into ``/workspace/app/app``. The missing path made
``intersect_launch_scopes`` raise, which killed the agent run right after its
first tool call.

The tests point the alias at a temporary directory so the layout can be
reproduced without a real ``/workspace`` mount.
"""

from dataclasses import replace

import pytest

from src.agent_runtime import resources
from src.agent_runtime.authority import OperationGrant, RequestAuthority
from src.agent_runtime.process_resources import intersect_launch_scopes
from src.agent_runtime.resource_binding import _resolve as resolve_binding
from src.agent_runtime.resources import (
    FilesystemResource, FilesystemRoot, NativeBackendResource, ProcessLaunchScope,
)
from src.containment import DEFAULT_REQUIRED


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    """A workspace at ``<alias>/app``, mirroring ``/workspace/app`` in Docker."""
    alias = (tmp_path / "workspace").resolve()
    workspace = alias / "app"
    workspace.mkdir(parents=True)
    (workspace / "a.txt").write_text("real")
    monkeypatch.setattr(resources, "WORKSPACE_ALIAS", str(alias))
    return alias, workspace


def test_workspace_root_under_alias_resolves_to_itself(mounted):
    _, workspace = mounted
    root = FilesystemRoot.seal(str(workspace), owner="alice")
    assert FilesystemResource.resolve(root, root.path).path == str(workspace)


def test_real_path_inside_root_is_not_rewritten(mounted):
    _, workspace = mounted
    root = FilesystemRoot.seal(str(workspace), owner="alice")
    resolved = FilesystemResource.resolve(root, str(workspace / "a.txt"))
    assert resolved.path == str(workspace / "a.txt")


@pytest.mark.parametrize("suffix,expected", [("", "."), ("/a.txt", "a.txt")])
def test_virtual_alias_still_maps_onto_the_root(mounted, suffix, expected):
    alias, workspace = mounted
    root = FilesystemRoot.seal(str(workspace), owner="alice")
    resolved = FilesystemResource.resolve(root, str(alias) + suffix)
    assert resolved.path == str((workspace / expected).resolve())


def test_launch_scopes_survive_intersection_for_workspace_under_alias(mounted):
    _, workspace = mounted
    parent = RequestAuthority("request", "alice", "thread", str(workspace), (OperationGrant("bash"),))
    child = RequestAuthority("child", "alice", "thread", str(workspace), (OperationGrant("bash"),))
    assert parent.launch_scopes
    assert parent.intersect(child).launch_scopes == child.launch_scopes


def test_unresolvable_child_launch_root_is_dropped_not_raised(tmp_path, monkeypatch):
    sub = tmp_path / "child"
    sub.mkdir()
    parent = RequestAuthority("request", "alice", "thread", str(tmp_path), (OperationGrant("bash"),))
    child_scope = ProcessLaunchScope(NativeBackendResource("bash"), FilesystemRoot.seal(sub, owner="alice"), DEFAULT_REQUIRED)
    child = replace(parent, launch_scopes=(child_scope,))

    # Validation passes, but the child root then cannot be observed from the
    # parent root (the shape of the original crash). It must narrow to
    # nothing instead of aborting the whole agent run.
    def unresolved(cls, root, selector, **kwargs):
        raise ValueError("Filesystem resource is unresolved or missing")

    monkeypatch.setattr(ProcessLaunchScope, "validate", lambda self: None)
    monkeypatch.setattr(FilesystemResource, "resolve", classmethod(unresolved))
    assert intersect_launch_scopes(parent.launch_scopes, child.launch_scopes) == ()


def test_resource_binding_does_not_double_prefix_for_real_path_under_alias(mounted):
    alias, workspace = mounted
    root = FilesystemRoot.seal(str(workspace), owner="alice")
    real_file = str(workspace / "a.txt")
    assert resolve_binding((root,), real_file, workspace=str(workspace), allow_missing=False).path == real_file
    assert resolve_binding((root,), str(workspace), workspace=str(workspace), allow_missing=False).path == str(workspace)
    assert resolve_binding((root,), str(alias) + "/a.txt", workspace=str(workspace), allow_missing=False).path == real_file
    assert resolve_binding((root,), str(alias), workspace=str(workspace), allow_missing=False).path == str(workspace)
