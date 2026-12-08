"""Execution-boundary regressions, without asserting a scientific run took place.

AiiDA daemon interfaces below follow aiida-core 2.9.3. SQLite and watchdog
subprocess checks exercise real storage/process behavior on the host.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from matwork import aiida_worker, keepalive, watchdog
from matwork.models import InputBundle


class Daemon:
    is_daemon_running = True

    def __init__(self, status="active", workers=1, error=None):
        self.status, self.workers, self.error = status, workers, error

    def get_status(self, timeout=None):
        if self.error:
            raise self.error
        return {"status": self.status, "pid": 999999}

    def get_number_of_workers(self, timeout=None):
        return self.workers


@pytest.mark.parametrize("receipt_digest,expected", [("b" * 64, False), ("a" * 64, True)])
def test_runtime_identity_distinguishes_same_version_rebuilt_wheels(tmp_path, monkeypatch, receipt_digest, expected):
    from importlib import metadata

    receipt = {"format": "matwork-runtime-install", "schema_version": "1.0",
               "wheel_sha256": receipt_digest, "installed_at": "test-installation"}
    (tmp_path / ".matwork-runtime.json").write_text(json.dumps(receipt), encoding="utf-8")
    distribution = SimpleNamespace(version="0.1.0", read_text=lambda _: json.dumps({
        "url": "file:///installed-build.whl", "archive_info": {"hashes": {"sha256": "a" * 64}}}))
    monkeypatch.setattr(metadata, "distribution", lambda _: distribution)
    monkeypatch.setattr(metadata, "distributions", lambda: [])
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    identity = aiida_worker.runtime_identity()
    assert identity["package_version"] == "0.1.0"
    assert identity["wheel_sha256"] == "a" * 64
    assert identity["manifest_matches_installed_wheel"] is expected


def test_stale_pid_file_is_not_proof_of_daemon_or_worker_health():
    # is_daemon_running is True for a stale but parseable PID file in AiiDA2.9.
    stale = Daemon(error=FileNotFoundError("stale endpoint"))
    assert stale.is_daemon_running
    result = aiida_worker.probe_daemon(stale)
    assert result["ready"] is False and result["responsive"] is False
    assert result["workers"] == 0
    assert aiida_worker.probe_daemon(Daemon(workers=0))["ready"] is False
    assert aiida_worker.probe_daemon(Daemon(status="stopped"))["ready"] is False
    assert aiida_worker.probe_daemon(Daemon(workers=1))["ready"] is True


def test_worker_health_fails_closed_despite_pid_and_installed_engines(monkeypatch, capsys):
    fake_aiida = ModuleType("aiida")
    fake_aiida.load_profile = lambda name: None
    fake_aiida.orm = SimpleNamespace(load_code=lambda label: object())
    monkeypatch.setitem(sys.modules, "aiida", fake_aiida)
    for name in ("aiida.engine", "aiida.engine.daemon"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    client_module = ModuleType("aiida.engine.daemon.client")
    client_module.get_daemon_client = lambda: Daemon(error=RuntimeError("daemon is unreachable"))
    monkeypatch.setitem(sys.modules, "aiida.engine.daemon.client", client_module)
    monkeypatch.setattr(aiida_worker.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(aiida_worker, "qe_engine_identity", lambda: {"ready": True, "binary_path": "/opt/validated/pw.x"})
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *a, **k: "boot-fixture" if str(path).replace("\\", "/").endswith("/proc/sys/kernel/random/boot_id") else read_text(path, *a, **k))
    assert aiida_worker.main(["--profile", "matwork", "health"]) == 0
    response = json.loads(capsys.readouterr().out.split(aiida_worker.MARKER)[-1])
    assert response["engines"]["qe"] and response["engines"]["lammps"]
    assert response["ready"] is False and response["daemon_running"] is False


def test_qe_binary_must_match_versioned_build_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(aiida_worker, "_QE_INSTALL_ROOT", tmp_path)
    binary = tmp_path / "bin" / "pw.x"
    binary.parent.mkdir()
    binary.write_bytes(b"Identity fixture only: this file is never executed")
    binary.chmod(0o755)
    assert aiida_worker.qe_engine_identity()["ready"] is False
    record = {"format": "matwork-qe-build", "schema_version": "1.0", "version": "7.6",
              "source_commit": aiida_worker._QE_SOURCE_COMMIT,
              "source_url": aiida_worker._QE_SOURCE_URL,
              "source_sha256": aiida_worker._QE_SOURCE_SHA256, "binary_path": str(binary),
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
    (tmp_path / "build-manifest.json").write_text(json.dumps(record), encoding="utf-8")
    assert aiida_worker.qe_engine_identity()["ready"] is True
    binary.write_bytes(b"Different same-name binary")
    result = aiida_worker.qe_engine_identity()
    assert result["ready"] is False and result["binary_matches_build_manifest"] is False


class Repository:
    def __init__(self, files):
        self.files = files

    def list_object_names(self):
        return list(self.files)

    @contextmanager
    def open(self, name, mode="rb"):
        assert mode == "rb"
        yield BytesIO(self.files[name])


class Outputs(dict):
    def __getattr__(self, name):
        return self[name]


def _workflow(files, *, terminated=True):
    retrieved = SimpleNamespace(uuid="retrieved-id", base=SimpleNamespace(repository=Repository(files)))
    calculation = SimpleNamespace(uuid="calcjob-id", process_type="aiida.calculations:matwork.raw",
                                  outputs=Outputs(retrieved=retrieved))
    return SimpleNamespace(uuid="workflow-id", is_terminated=terminated, called=[calculation],
                           description=json.dumps({"boot_id": "boot-fixture"}),
                           base=SimpleNamespace(extras={}), is_killed=False, is_excepted=False,
                           is_finished=True, is_finished_ok=True, process_state=SimpleNamespace(value="finished"),
                           exit_status=0, process_status=None, outputs=Outputs())


def test_terminal_status_includes_bounded_real_retrieved_log_and_source():
    data = b"earlier omitted\n" + b"x" * 210000 + b"\nJOB DONE.\n"
    node = _workflow({"engine.stdout": data, "engine.stderr": b"actual stderr fixture"})
    status = aiida_worker._status(node, "boot-fixture")
    assert status["stdout_tail"].endswith("JOB DONE.\n")
    assert "earlier omitted" not in status["stdout_tail"]
    assert len(status["stdout_tail"].encode()) <= 200000
    assert status["stderr_tail"] in status["log"]
    source = status["artifact_source"]
    assert source["calcjob_uuid"] == "calcjob-id" and source["retrieved_uuid"] == "retrieved-id"
    assert source["files"]["stdout_tail"]["truncated"] is True
    assert source["files"]["stdout_tail"]["repository_path"] == "engine.stdout"
    # Retrieval excerpts cannot promote or alter an execution/science state.
    assert status["state"] == "SUCCEEDED"
    assert "scientific_status" not in status


def test_running_or_ambiguous_child_logs_are_never_presented_as_verified():
    assert aiida_worker._retrieved_log_tail(_workflow({"engine.stdout": b"partial"}, terminated=False)) == {}
    node = _workflow({"engine.stdout": b"first"})
    node.called.append(node.called[0])
    assert "log" not in aiida_worker._retrieved_log_tail(node)
    boot_changed = _workflow({"engine.stdout": b"partial"}, terminated=False)
    assert aiida_worker._status(boot_changed, "different-boot")["state"] == "UNKNOWN"


def test_lammps_uses_engine_log_instead_of_stdout_echo():
    logs = aiida_worker._retrieved_log_tail(_workflow({"log.lammps": b"LAMMPS actual log", "engine.stdout": b"other text"}))
    assert logs["stdout_tail"] == "LAMMPS actual log"
    assert logs["artifact_source"]["files"]["stdout_tail"]["repository_path"] == "log.lammps"


def test_sqlite_keepalive_observes_tasks_committed_after_first_read(tmp_path):
    path = tmp_path / "holder.sqlite"
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE work(state TEXT)")
    writer.commit()
    reader = sqlite3.connect(path)

    class Query:
        def append(self, *args, **kwargs):
            return self

        def count(self):
            if not reader.in_transaction:
                reader.execute("BEGIN")
            return reader.execute("SELECT COUNT(*) FROM work WHERE state='running'").fetchone()[0]

    orm = SimpleNamespace(QueryBuilder=Query, WorkChainNode=object)
    storage = SimpleNamespace(get_session=lambda: reader)
    try:
        assert keepalive.active_workflow_count(orm, storage) == 0
        writer.execute("INSERT INTO work VALUES('running')")
        writer.commit()
        assert keepalive.active_workflow_count(orm, storage) == 1
        writer.execute("DELETE FROM work")
        writer.commit()
        assert keepalive.active_workflow_count(orm, storage) == 0
    finally:
        reader.close()
        writer.close()


def test_stage_assets_rejects_changed_bytes_before_creating_folder_objects(tmp_path):
    import hashlib

    source = tmp_path / "asset.UPF"
    source.write_bytes(b"original test bytes; not a simulation model")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    bundle = InputBundle(engine="qe", files={"qe.in": "fixture"}, metadata={"asset_targets": {"pseudo/Si.UPF": checksum}})
    calls = []
    folder = SimpleNamespace(put_object_from_filelike=lambda handle, target: calls.append((target, handle.read())))
    source.write_bytes(b"changed test bytes")
    with pytest.raises(ValueError, match="SHA256"):
        aiida_worker._stage_assets(folder, bundle, {"pseudo/Si.UPF": str(source)}, lambda value: value)
    assert not calls


@pytest.mark.parametrize("returncode", [0, 7])
def test_watchdog_records_real_control_process_exit_not_fake_engine_result(tmp_path, monkeypatch, returncode):
    monkeypatch.chdir(tmp_path)
    spec = {"executable": sys.executable, "args": ["-c", f"raise SystemExit({returncode})"],
            "stdin": None, "mpi_ranks": 1, "omp_threads": 1, "timeout_seconds": 5}
    path = tmp_path / "control.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert watchdog.main(["--spec", str(path)]) == returncode
    evidence = json.loads((tmp_path / "watchdog_result.json").read_text())
    assert evidence["returncode"] == returncode and evidence["timed_out"] is False


def test_watchdog_deadline_terminates_a_real_sleeping_control_process(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = {"executable": sys.executable, "args": ["-c", "import time; time.sleep(30)"],
            "stdin": None, "mpi_ranks": 1, "omp_threads": 1, "timeout_seconds": .05}
    path = tmp_path / "control.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert watchdog.main(["--spec", str(path)]) == 124
    evidence = json.loads((tmp_path / "watchdog_result.json").read_text())
    assert evidence["timed_out"] is True and evidence["returncode"] != 0
    assert evidence["elapsed_seconds"] < 10

def test_idle_stale_daemon_uses_aiida_safe_start_without_pid_kill(tmp_path, monkeypatch):
    class StaleDaemon(Daemon):
        _is_pid_file_stale = True

        def __init__(self):
            super().__init__(error=RuntimeError("stale endpoint"))
            self.starts = []

        def start_daemon(self, **kwargs):
            self.starts.append(kwargs)
            self.error = None
            self._is_pid_file_stale = False

    class Query:
        def append(self, *args, **kwargs):
            return self

        def count(self):
            return 0

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    daemon = StaleDaemon()
    orm = SimpleNamespace(QueryBuilder=Query, ProcessNode=object)
    result = aiida_worker.ensure_daemon(daemon, orm, "matwork")
    assert result["ready"] and result["recovered_idle_daemon"]
    assert daemon.starts == [{"number_workers": 1, "wait": True, "timeout": 8}]


def test_unfinished_profile_never_automatically_starts_daemon_or_replays(tmp_path, monkeypatch):
    class StaleDaemon(Daemon):
        _is_pid_file_stale = True

        def start_daemon(self, **kwargs):
            raise AssertionError("Starting a daemon could replay an old persisted task")

    class Query:
        def append(self, *args, **kwargs):
            return self

        def count(self):
            return 2

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    daemon = StaleDaemon(error=RuntimeError("stale old boot"))
    result = aiida_worker.ensure_daemon(daemon, SimpleNamespace(QueryBuilder=Query, ProcessNode=object), "matwork")
    assert result["ready"] is False and result["recovery_blocked"] is True
    assert result["unfinished_processes"] == 2


def test_live_unresponsive_daemon_is_not_replaced():
    class LiveDaemon(Daemon):
        _is_pid_file_stale = False

        def start_daemon(self, **kwargs):
            raise AssertionError("Do not replace an existing live daemon")

    result = aiida_worker.ensure_daemon(LiveDaemon(error=RuntimeError("unresponsive")), object(), "matwork")
    assert result["ready"] is False


def test_backend_heartbeat_extends_an_empty_queue_beyond_idle_window(tmp_path):
    source = tmp_path / "heartbeat.json"
    source.write_text(json.dumps({"schema_version": "1.0", "profile": "matwork", "updated_at": 200}), encoding="utf-8")
    fresh = keepalive.heartbeat_is_fresh(source, "matwork", now=205)
    assert fresh
    needed, idle = keepalive.lifetime_still_needed(0, fresh, idle_since=0, now=205)
    assert needed and idle == 205  # no expiry merely because the queue was empty
    assert keepalive.heartbeat_is_fresh(source, "matwork", now=231) is False
    assert keepalive.heartbeat_is_fresh(source, "different", now=205) is False
    assert keepalive.lifetime_still_needed(0, False, idle, now=294)[0]
    assert not keepalive.lifetime_still_needed(0, False, idle, now=296)[0]
    # Closing the backend must never expire a still-active scientific workflow.
    assert keepalive.lifetime_still_needed(1, False, idle, now=10000) == (True, 10000)
    source.write_text('{"schema_version":"1.0","profile":"matwork","updated_at":true}', encoding="utf-8")
    assert not keepalive.heartbeat_is_fresh(source, "matwork", now=1)


def test_runtime_tick_renews_only_its_own_holder_without_restarting_engines(tmp_path, monkeypatch):
    from matwork.backend import runtime as module

    class Holder:
        dead = False

        def poll(self):
            return 0 if self.dead else None

    processes = []
    clock = [100.0]
    monkeypatch.setattr(module.platform, "system", lambda: "Windows")
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    bridge = module.RuntimeBridge(tmp_path)
    monkeypatch.setattr(bridge, "_prefix", lambda: ["wsl.exe", "--exec", "python", "-m", "matwork.aiida_worker", "--profile", "matwork"])
    monkeypatch.setattr(bridge, "_linux_path", lambda value: "/mnt/fixture/" + Path(value).name)

    def spawn(command, **kwargs):
        assert "matwork.keepalive" in command and "--heartbeat" in command
        process = Holder()
        processes.append(process)
        return process

    monkeypatch.setattr(module.subprocess, "Popen", spawn)
    bridge._keep_wsl_alive(persistent=True)
    heartbeat = bridge._heartbeat_path()
    assert json.loads(heartbeat.read_text())["updated_at"] == 100
    clock[0] = 300
    bridge.maintain_lifetime()
    assert len(processes) == 1
    assert json.loads(heartbeat.read_text())["updated_at"] == 300
    processes[0].dead = True
    clock[0] = 400
    bridge.maintain_lifetime()
    assert len(processes) == 2
    bridge.close()
    clock[0] = 800
    bridge.maintain_lifetime()
    assert json.loads(heartbeat.read_text())["updated_at"] == 400
    assert not keepalive.heartbeat_is_fresh(heartbeat, "matwork", now=800)

def test_watchdog_memory_guard_kills_actual_allocating_child_tree(tmp_path, monkeypatch):
    import psutil

    monkeypatch.chdir(tmp_path)
    child = "import time; memory=bytearray(80*1024*1024); time.sleep(30)"
    parent = ("import subprocess,sys,time; "
              f"child=subprocess.Popen([sys.executable,'-c',{child!r}]); "
              "open('allocated-child.pid','w').write(str(child.pid)); time.sleep(30)")
    spec = {"executable": sys.executable, "args": ["-c", parent], "stdin": None,
            "mpi_ranks": 1, "omp_threads": 1, "timeout_seconds": 15, "memory_limit_gb": .04}
    path = tmp_path / "memory-control.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert watchdog.main(["--spec", str(path)]) == 137
    evidence = json.loads((tmp_path / "watchdog_result.json").read_text())
    assert evidence["memory_exceeded"] is True
    assert evidence["peak_memory_rss_sum_gb"] > .04 and evidence["memory_limit_gb"] == .04
    assert evidence["timed_out"] is False
    child_pid = int((tmp_path / "allocated-child.pid").read_text())
    try:
        process = psutil.Process(child_pid)
    except psutil.NoSuchProcess:
        return
    assert not process.is_running() or process.status() == psutil.STATUS_ZOMBIE


@pytest.mark.parametrize("ceiling", [0, -1, 29, float("inf"), float("nan")])
def test_watchdog_rejects_memory_ceilings_outside_fixed_policy(tmp_path, monkeypatch, ceiling):
    monkeypatch.chdir(tmp_path)
    spec = {"executable": sys.executable, "args": ["-c", "raise RuntimeError('must not run')"],
            "mpi_ranks": 1, "omp_threads": 1, "timeout_seconds": 5, "memory_limit_gb": ceiling}
    path = tmp_path / "invalid-memory.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="28GiB"):
        watchdog.main(["--spec", str(path)])
    assert not (tmp_path / "watchdog_result.json").exists()
