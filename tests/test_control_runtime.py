"""Execution-boundary tests. Python fixtures are not scientific engine runs."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from matwork.aiida_worker import _stage_assets, _status
from matwork.backend.client import BackendClient
from matwork.backend.runtime import MARKER, RuntimeBridge, SubmissionUnknownError, decode_output
from matwork.models import InputBundle


def test_asset_staging_hashes_and_copies_identical_bytes(tmp_path):
    asset = tmp_path / "potential.sw"
    original = b"immutable test bytes"
    asset.write_bytes(original)
    bundle = InputBundle(engine="lammps", files={"in.lammps": "input"},
                         metadata={"asset_targets": {"Si.sw": hashlib.sha256(original).hexdigest()}})
    copied = {}

    class Folder:
        def put_object_from_filelike(self, stream, name):
            asset.write_bytes(b"changed after read")
            copied[name] = stream.read()

    _stage_assets(Folder(), bundle, {"Si.sw": str(asset)}, lambda value: value)
    assert copied == {"Si.sw": original}
    with pytest.raises(ValueError, match="SHA256"):
        _stage_assets(Folder(), bundle, {"Si.sw": str(asset)}, lambda value: value)
    with pytest.raises(ValueError, match="清单"):
        _stage_assets(Folder(), bundle, {}, lambda value: value)


def test_active_process_requires_atomic_boot_identity():
    node = SimpleNamespace(description=json.dumps({"boot_id": "previous-boot"}), uuid="a-process",
                           is_terminated=False, base=SimpleNamespace(extras=SimpleNamespace(get=lambda *args: None)))
    assert _status(node, "new-boot")["state"] == "UNKNOWN"
    node.description = "{}"
    assert _status(node, "new-boot")["state"] == "UNKNOWN"


def test_wsl_control_is_argv_only_and_preserves_ambiguous_submission(tmp_path, monkeypatch):
    import matwork.backend.runtime as module

    monkeypatch.setattr(module.platform, "system", lambda: "Windows")
    monkeypatch.setattr(module.shutil, "which", lambda name: "wsl.exe")
    runtime = RuntimeBridge(tmp_path, distribution="Ubuntu With Spaces", linux_user="matwork")
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout=(MARKER + '{"ready":true}').encode(), stderr=b"", returncode=0)

    monkeypatch.setattr(module.subprocess, "run", run)
    assert runtime._call("health")["ready"]
    assert calls[0][0][:7] == ["wsl.exe", "--distribution", "Ubuntu With Spaces", "--user", "matwork", "--exec", "/opt/matwork/venv/bin/python"]
    assert "shell" not in calls[0][1]

    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(module.subprocess, "run", timed_out)
    with pytest.raises(SubmissionUnknownError):
        runtime._call("submit", "/mnt/d/input with spaces.json", timeout=1)
    assert "Ubuntu" in decode_output("Ubuntu\r\n".encode("utf-16-le"))


def test_failed_connection_attempt_closes_http_client(tmp_path, monkeypatch):
    import httpx

    import matwork.backend.client as module

    (tmp_path / "api.token").write_text("a" * 64)
    (tmp_path / "endpoint.json").write_text('{"port":25678}')
    closed = []

    class Candidate:
        def __init__(self, **kwargs):
            pass

        def get(self, *args, **kwargs):
            raise httpx.ConnectError("connection refused")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(module.httpx, "Client", Candidate)
    assert BackendClient(tmp_path, start=False)._connect() is False
    assert closed == [True]


def test_watchdog_enforces_deadline_and_kills_descendants(tmp_path):
    from matwork import watchdog

    pid_file = tmp_path / "child.pid"
    code = ("import subprocess,sys,time,pathlib; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(60)")
    specification = {"executable": sys.executable, "args": ["-c", code], "mpi_ranks": 1,
                     "omp_threads": 1, "timeout_seconds": 1}
    spec_file = tmp_path / "execution.json"
    spec_file.write_text(json.dumps(specification))
    completed = subprocess.run([sys.executable, str(Path(watchdog.__file__)), "--spec", str(spec_file)],
                               cwd=tmp_path, capture_output=True, timeout=30)
    assert completed.returncode == 124, completed.stderr.decode(errors="replace")
    evidence = json.loads((tmp_path / "watchdog_result.json").read_text())
    assert evidence["timed_out"] is True
    assert evidence["returncode"] != 0
    assert not psutil.pid_exists(int(pid_file.read_text()))


def test_background_survives_client_exit_and_catalog_survives_restart(tmp_path):
    root = tmp_path / "persistent-data"
    client = BackendClient(root)
    pid = json.loads((root / "endpoint.json").read_text())["pid"]
    project = client.create_project("后台生命周期验证")
    client.close()
    assert psutil.pid_exists(pid)
    reconnected = BackendClient(root)
    assert reconnected.list_projects()[0]["id"] == project["id"]
    assert json.loads((root / "endpoint.json").read_text())["pid"] == pid
    reconnected.shutdown()
    reconnected.close()
    psutil.Process(pid).wait(timeout=15)
    restarted = BackendClient(root)
    new_pid = json.loads((root / "endpoint.json").read_text())["pid"]
    try:
        assert new_pid != pid
        assert restarted.list_projects()[0]["id"] == project["id"]
    finally:
        restarted.close()
        stopped = subprocess.run([sys.executable, "-m", "matwork", "--stop-backend", "--data-dir", str(root)],
                                 capture_output=True, timeout=40)
        assert stopped.returncode == 0, stopped.stderr.decode(errors="replace")
        assert not psutil.pid_exists(new_pid), "The installer stop command must wait until the backend has exited"
