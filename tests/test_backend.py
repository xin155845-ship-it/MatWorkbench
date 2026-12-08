"""Behavioral tests for persistence and the only-executor admission boundary."""
import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from matwork import installation
from matwork.backend.api import create_app
from matwork.backend.client import BackendClient
from matwork.backend.runtime import RuntimeUnavailable, SubmissionUnknownError
from matwork.backend.service import ACTIVE, DEFAULT_SETTINGS, Service, ServiceClosingError
from matwork.models import MDSettings, QESettings, WorkflowRequest
from matwork.science.structures import build_si_bulk


def minimal_upf(element="Si"):
    # A format-inspection fixture, not numerical data for a real QE calculation.
    return f'''<UPF version="2.0.1">
<PP_HEADER element="{element}" functional="PBE" z_valence="4.0" pseudo_type="NC"/>
<PP_MESH><PP_R>0.1 0.2</PP_R></PP_MESH>
<PP_LOCAL>0.0 0.0</PP_LOCAL><PP_RHOATOM>1.0 1.0</PP_RHOATOM>
</UPF>'''


def test_legacy_request_missing_optional_surface_fields_is_still_idempotent(setup):
    from matwork.backend.runtime import content_hash

    service, runtime, _, _, request = setup
    original = service.submit(request)
    before = service.store.one("SELECT * FROM runs WHERE id=?", (original['id'],))
    extra = json.loads(before['extra'])
    legacy = extra['original_request']
    normalized = json.loads(before['request'])
    for name in ('total_magnetization', 'dipole_correction', 'dipole_axis', 'dipole_position', 'dipole_width'):
        legacy['qe'].pop(name)
        normalized['qe'].pop(name)
    payload = json.dumps(normalized)
    digest = content_hash(legacy)
    service.store.execute("UPDATE runs SET request=?,extra=?,payload_hash=? WHERE id=?", (payload, json.dumps(extra), digest, original['id']))
    assert service.submit(request)['id'] == original['id']
    assert len(runtime.submissions) == 1
    after = service.store.one("SELECT * FROM runs WHERE id=?", (original['id'],))
    assert after['request'] == payload and after['payload_hash'] == digest
    changed = request.model_copy(deep=True)
    changed.qe.dipole_correction = True
    with pytest.raises(ValueError, match='不同输入'):
        service.submit(changed)


def test_legacy_default_expansion_requires_matching_original_input_hash(setup):
    from matwork.backend.runtime import content_hash

    service, _, _, _, request = setup
    original = service.submit(request)
    row = service.store.one("SELECT extra FROM runs WHERE id=?", (original['id'],))
    extra = json.loads(row['extra'])
    legacy = extra['original_request']
    legacy['qe'].pop('total_magnetization')
    digest = content_hash(legacy)
    legacy['qe']['ecutwfc_ry'] += 1
    service.store.execute("UPDATE runs SET extra=?,payload_hash=? WHERE id=?", (json.dumps(extra), digest, original['id']))
    with pytest.raises(ValueError, match='完整性'):
        service.submit(request)


VALID_SW = "# Inspection fixture, not an engine validation or accuracy reference\n# UNITS: metal\nSi Si Si 2.1683 2.0951 1.8 21.0 1.2 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0\n"


class FakeRuntime:
    """A protocol fake, never a scientific result or substitute executor."""
    def __init__(self):
        self.submissions = []
        self.cancellations = []
        self.submit_error = None
        self.reconciled = {"found": False, "state": "UNKNOWN"}
        self.polled = {"state": "RUNNING", "workflow_uuid": "aiida-real-process-reference"}

    def submit(self, request, bundle, assets):
        self.submissions.append((request, bundle, assets))
        if self.submit_error:
            raise self.submit_error
        return {"state": "RUNNING", "workflow_uuid": "aiida-real-process-reference"}

    def cancel(self, workflow_uuid):
        self.cancellations.append(workflow_uuid)
        return {"state": "CANCELLED", "workflow_uuid": workflow_uuid}

    def reconcile(self, submission_id):
        return self.reconciled

    def poll(self, workflow_uuid):
        return {**self.polled, "workflow_uuid": workflow_uuid}

    def health(self):
        return {"ready": False, "engines": {}, "message": "protocol fixture; no engine installed"}

    def configure(self, settings):
        self.settings = settings


@pytest.fixture
def setup(tmp_path):
    runtime = FakeRuntime()
    service = Service(tmp_path / "data", runtime=runtime)
    project = service.create_project("Si晶体研究")
    structure = build_si_bulk()
    service.save_structure(project["id"], structure)
    pseudo = tmp_path / "Si test.UPF"
    pseudo.write_text(minimal_upf(), encoding="utf-8")
    request = WorkflowRequest(project_id=project["id"], structure_id=structure.id,
                              qe=QESettings(pseudopotentials={"Si": str(pseudo)}))
    return service, runtime, project, structure, request


def test_structure_versions_are_immutable_and_project_scoped(setup, tmp_path):
    service, runtime, project, structure, _ = setup
    assert service.save_structure(project["id"], structure).id == structure.id
    modified = structure.model_copy(deep=True)
    modified.sites[0].position = (0.1, 0.0, 0.0)
    with pytest.raises(ValueError, match="不可改写"):
        service.save_structure(project["id"], modified)
    other = service.create_project("独立项目")
    modified = structure.model_copy(update={"id": "another-version", "parent_id": structure.id})
    with pytest.raises(ValueError, match="父结构"):
        service.save_structure(other["id"], modified)
    restored = Service(service.root, runtime=runtime)
    assert restored.get_structure(structure.id).model_dump() == structure.model_dump()


def test_submission_is_idempotent_across_facades_and_payload_conflicts(setup):
    service, runtime, project, structure, request = setup
    other = Service(service.root, runtime=runtime)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda facade: facade.submit(request), (service, other)))
    assert results[0]["id"] == results[1]["id"]
    assert len(runtime.submissions) == 1
    different = request.model_copy(deep=True)
    different.qe.mixing_beta = .2
    with pytest.raises(ValueError, match="不同输入"):
        service.submit(different)
    assert len(service.events(results[0]["id"])) >= 3
    last = service.events(results[0]["id"])[-1]["id"]
    assert service.events(results[0]["id"], after=last) == []


def test_missing_asset_blocks_without_crossing_execution_boundary(setup):
    service, runtime, _, _, request = setup
    request.qe.pseudopotentials = {"Si": "not-installed.UPF"}
    preview = service.preview(request)
    assert any(c.code == "ASSET_UNAVAILABLE" for c in preview.checks)
    run = service.submit(request)
    assert run["state"] == "BLOCKED"
    assert not runtime.submissions
    assert run["result"] is None


def test_export_inputs_includes_real_assets_and_never_overwrites(setup, tmp_path):
    service, runtime, _, _, request = setup
    target = tmp_path / "complete-input"
    exported = service.export_inputs(request, str(target))
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert exported["files"] == 2
    assert "qe.in" in manifest["files"]
    assert any(name.startswith("pseudo/") for name in manifest["files"])
    pseudo_record = next(record for name, record in manifest["files"].items() if name.startswith("pseudo/"))
    assert pseudo_record["content_inspection"]["element"] == "Si"
    assert pseudo_record["content_inspection"]["engine_numerical_validation_required"] is True
    for name, record in manifest["files"].items():
        assert hashlib.sha256((target / name).read_bytes()).hexdigest() == record["sha256"]
    assert not runtime.submissions
    with pytest.raises(ValueError, match="空文件夹"):
        service.export_inputs(request, str(target))


@pytest.mark.parametrize("content,fragment", [("renamed random bytes", "PP_HEADER"), (minimal_upf("C"), "不能映射到Si")])
def test_renamed_or_element_mismatched_pseudopotential_is_blocked(setup, tmp_path, content, fragment):
    service, runtime, _, _, request = setup
    disguised = tmp_path / "pretend-Si.UPF"
    disguised.write_text(content, encoding="utf-8")
    request.qe.pseudopotentials = {"Si": str(disguised)}
    # Registration is a ledger entry, not evidence of scientific compatibility.
    service.register_asset(str(disguised), "pseudopotential")
    preview = service.preview(request)
    assert any(fragment in check.message and check.level == "error" for check in preview.checks)
    run = service.submit(request)
    assert run["state"] == "BLOCKED"
    assert not runtime.submissions
    with pytest.raises(ValueError, match="未通过检查"):
        service.export_inputs(request, str(tmp_path / "invalid-input"))
    assert not (tmp_path / "invalid-input" / "manifest.json").exists()


def test_sw_content_is_inspected_before_normalizing_filename(setup, tmp_path):
    service, runtime, project, structure, _ = setup
    source = tmp_path / "model.txt"
    source.write_text(VALID_SW, encoding="utf-8")
    request = WorkflowRequest(project_id=project["id"], structure_id=structure.id, engine="lammps", md=MDSettings(potential_file=str(source)))
    bundle = service.preview(request)
    assert not any(check.level == "error" for check in bundle.checks)
    assert bundle.metadata["assets"][0]["content_inspection"]["format"] == "sw"
    service.export_inputs(request, str(tmp_path / "valid-sw"))
    manifest = json.loads((tmp_path / "valid-sw" / "manifest.json").read_text(encoding="utf-8"))
    model = next(value for value in manifest["files"].values() if value["kind"] == "potential")
    assert model["content_inspection"]["units"] == "metal"
    fake_sw = tmp_path / "actually-carbon.sw"
    fake_sw.write_text(VALID_SW.replace("Si Si Si", "C C C"), encoding="utf-8")
    bad = request.model_copy(deep=True)
    bad.md.potential_file = str(fake_sw)
    assert service.submit(bad)["state"] == "BLOCKED"
    assert not runtime.submissions


def test_api_rejects_invalid_asset_execution_and_complete_export(setup, tmp_path):
    service, runtime, _, _, request = setup
    invalid = tmp_path / "fake.UPF"
    invalid.write_text("not UPF", encoding="utf-8")
    request.qe.pseudopotentials = {"Si": str(invalid)}
    headers = {"Authorization": "Bearer " + "long-test-token-for-asset-validation"}
    client = TestClient(create_app(service, token="long-test-token-for-asset-validation"))
    registered = client.post("/assets", headers=headers, json={"path": str(invalid), "kind": "pseudopotential"})
    assert registered.status_code == 201
    response = client.post("/workflows/submit", headers=headers, json=request.model_dump(mode="json"))
    assert response.status_code == 202 and response.json()["state"] == "BLOCKED"
    response = client.post("/workflows/export-inputs", headers=headers, json={"request": request.model_dump(mode="json"), "directory": str(tmp_path / "invalid-api-export")})
    assert response.status_code == 422
    assert "PP_HEADER" in response.json()["detail"]
    assert not runtime.submissions


def test_asset_is_copied_and_corruption_stops_queued_work(setup):
    service, runtime, _, _, request = setup
    first = service.submit(request)
    second_request = request.model_copy(update={"submission_id": "another-unique-submit"})
    second = service.submit(second_request)
    assert second["state"] == "QUEUED"
    asset = service.list_assets()[0]
    from pathlib import Path
    stored = Path(asset["path"])
    assert stored.parent == service.asset_root
    assert stored.name == asset["sha256"]
    assert service.register_asset(request.qe.pseudopotentials["Si"], "pseudopotential")["id"] == asset["id"]
    stored.write_bytes(b"corruption")
    service.cancel(first["id"])
    service.tick()
    assert service.get_run(second["id"])["state"] == "BLOCKED"
    assert len(runtime.submissions) == 1


def test_queue_cancellation_and_runtime_cancellation_are_distinct(setup):
    service, runtime, _, _, request = setup
    running = service.submit(request)
    waiting = service.submit(request.model_copy(update={"submission_id": "second-submit"}))
    assert waiting["state"] == "QUEUED"
    assert service.cancel(waiting["id"])["state"] == "CANCELLED"
    assert not runtime.cancellations
    assert service.cancel(running["id"])["state"] == "CANCELLED"
    assert runtime.cancellations == [running["workflow_uuid"]]
    service.cancel(running["id"])
    assert len(runtime.cancellations) == 1


def test_unknown_submission_never_retries_or_admits_another_heavy_job(setup):
    service, runtime, _, _, request = setup
    runtime.submit_error = SubmissionUnknownError("transport timed out after possible acceptance")
    first = service.submit(request)
    assert first["state"] == "UNKNOWN"
    queued = service.submit(request.model_copy(update={"submission_id": "second-submit"}))
    assert queued["state"] == "QUEUED"
    service.tick()
    service.tick()
    assert len(runtime.submissions) == 1
    assert service.get_run(first["id"])["state"] == "UNKNOWN"
    service.cancel(first["id"])
    runtime.reconciled = {"workflow_uuid": "found-original-process", "state": "RUNNING"}
    runtime.submit_error = None
    service.tick()
    assert "found-original-process" in runtime.cancellations
    assert service.get_run(first["id"])["state"] == "CANCELLED"
    assert len(runtime.submissions) == 2  # Only the distinct queued request.


def test_revocation_proof_releases_unknown_without_reusing_old_submission(setup):
    service, runtime, _, _, request = setup
    runtime.submit_error = SubmissionUnknownError("transport failed")
    first = service.submit(request)
    second_request = request.model_copy(update={"submission_id": "different-pending-submit"})
    second = service.submit(second_request)
    runtime.reconciled = {"found": False, "state": "UNKNOWN", "safe_not_submitted": True,
                          "submission_revoked": True, "submission_id": request.submission_id}
    runtime.submit_error = None
    service.tick()
    resolved = service.get_run(first["id"])
    assert resolved["state"] == "BLOCKED"
    assert "旧编号撤销" in resolved["message"]
    assert resolved["extra"]["submission_revoked"] is True
    assert service.get_run(second["id"])["state"] == "RUNNING"
    assert [call[0].submission_id for call in runtime.submissions] == [request.submission_id, second_request.submission_id]
    assert service.submit(request)["id"] == first["id"]
    assert len(runtime.submissions) == 2


@pytest.mark.parametrize("proof", [
    {"safe_not_submitted": True},
    {"submission_revoked": True},
    {"safe_not_submitted": True, "submission_revoked": True, "submission_id": "foreign-submission-id"},
])
def test_incomplete_or_mismatched_revocation_evidence_keeps_unknown(setup, proof):
    service, runtime, _, _, request = setup
    runtime.submit_error = SubmissionUnknownError("uncertain transport")
    run = service.submit(request)
    runtime.reconciled = {"found": False, "state": "UNKNOWN", **proof}
    service.tick()
    assert service.get_run(run["id"])["state"] == "UNKNOWN"
    assert len(runtime.submissions) == 1


def test_shutdown_wins_and_blocks_other_facades_and_api(setup):
    service, runtime, _, _, request = setup
    other = Service(service.root, runtime=runtime)
    assert service.begin_shutdown() == {"ready": True, "pending_run_ids": []}
    with pytest.raises(ServiceClosingError):
        other.submit(request)
    service.tick()
    assert not runtime.submissions
    assert not service.list_runs()
    client = TestClient(create_app(service, token="long-shutdown-guard-test-token"))
    response = client.post("/workflows/submit", headers={"Authorization": "Bearer long-shutdown-guard-test-token"}, json=request.model_dump(mode="json"))
    assert response.status_code == 409
    assert "正在停止" in response.json()["detail"]


def test_submit_wins_shutdown_waits_and_then_reopens_admission(setup):
    from threading import Event
    service, runtime, _, _, request = setup
    entered, release = Event(), Event()
    normal_submit = runtime.submit
    def slow_submit(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return normal_submit(*args, **kwargs)
    runtime.submit = slow_submit
    with ThreadPoolExecutor(max_workers=2) as pool:
        submission = pool.submit(service.submit, request)
        assert entered.wait(timeout=10)
        shutdown = pool.submit(service.begin_shutdown)
        # The submitter holds the admission lock while crossing the boundary.
        assert not shutdown.done()
        release.set()
        run = submission.result(timeout=10)
        decision = shutdown.result(timeout=10)
    assert decision == {"ready": False, "pending_run_ids": [run["id"]]}
    waiting = service.submit(request.model_copy(update={"submission_id": "admitted-after-refused-shutdown"}))
    assert waiting["state"] == "QUEUED"
    assert len(runtime.submissions) == 1


def test_shutdown_submit_race_has_only_two_safe_outcomes(setup):
    from threading import Barrier
    service, runtime, _, _, request = setup
    barrier = Barrier(2)
    def submit():
        barrier.wait(timeout=10)
        try:
            return service.submit(request)
        except ServiceClosingError:
            return None
    def stop():
        barrier.wait(timeout=10)
        return service.begin_shutdown()
    with ThreadPoolExecutor(max_workers=2) as pool:
        submitted, stopped = pool.submit(submit), pool.submit(stop)
        run, decision = submitted.result(timeout=10), stopped.result(timeout=10)
    if decision["ready"]:
        assert run is None and not runtime.submissions
    else:
        assert run["state"] == "RUNNING"
        assert decision["pending_run_ids"] == [run["id"]]


def test_stale_shutdown_owner_cannot_wedge_a_restarted_backend(setup):
    import os

    import psutil
    service, runtime, _, _, request = setup
    # Same PID with a different creation time models OS PID reuse after exit.
    service.store.execute("INSERT INTO service_control(key,value) VALUES('quiesce',?)", (json.dumps({"pid": os.getpid(), "process_started_at": psutil.Process().create_time() - 1000}),))
    restored = Service(service.root, runtime=runtime)
    assert restored.submit(request)["state"] == "RUNNING"
    assert service.store.one("SELECT value FROM service_control WHERE key='quiesce'") is None


def test_known_not_submitted_failure_is_blocked_not_unknown(setup):
    service, runtime, _, _, request = setup
    runtime.submit_error = RuntimeUnavailable("WSL not configured; no request accepted")
    run = service.submit(request)
    assert run["state"] == "BLOCKED"
    assert service.submit(request)["id"] == run["id"]
    assert len(runtime.submissions) == 1


def test_restart_reconciles_persisted_submitting_without_duplicate(setup):
    service, runtime, _, _, request = setup
    run = service.submit(request)
    service.store.execute("UPDATE runs SET state='SUBMITTING',workflow_uuid=NULL WHERE id=?", (run["id"],))
    runtime.reconciled = {"workflow_uuid": "recovered-process", "state": "RUNNING"}
    restored = Service(service.root, runtime=runtime)
    restored.tick()
    assert restored.get_run(run["id"])["workflow_uuid"] == "recovered-process"
    assert len(runtime.submissions) == 1


def test_environment_cannot_switch_while_task_identity_is_live(setup):
    service, runtime, _, _, request = setup
    assert service.set_settings({"profile": "lab_profile"})["profile"] == "lab_profile"
    run = service.submit(request)
    with pytest.raises(ValueError, match="活动"):
        service.set_settings({"profile": "another_profile"})
    service.cancel(run["id"])
    with pytest.raises(ValueError):
        service.set_settings({"linux_python": "python; arbitrary command"})


@pytest.mark.parametrize("pending_state", sorted(ACTIVE | {"QUEUED"}))
@pytest.mark.parametrize("field,value", [
    ("distribution", "different-ubuntu"),
    ("profile", "different_profile"),
    ("linux_user", "another_user"),
    ("linux_python", "/opt/other/venv/bin/python"),
])
def test_environment_changes_are_blocked_for_every_pending_identity(setup, pending_state, field, value):
    service, runtime, _, _, request = setup
    run = service.submit(request)
    service.store.execute("UPDATE runs SET state=? WHERE id=?", (pending_state, run["id"]))
    other = Service(service.root, runtime=FakeRuntime())
    before = service.get_settings()
    with pytest.raises(ValueError, match="待核对、排队或运行"):
        other.set_settings({field: value})
    assert service.get_settings() == before
    assert other.set_settings({field: before[field]}) == before
    assert other.set_settings(before) == before
    assert other.set_settings({}) == before
    assert len(runtime.submissions) == 1


@pytest.mark.parametrize("terminal_state", ["SUCCEEDED", "FAILED", "CANCELLED", "IMPORTED", "BLOCKED"])
def test_environment_changes_are_allowed_after_terminal_records(setup, terminal_state):
    service, _, _, _, request = setup
    run = service.submit(request)
    service.store.execute("UPDATE runs SET state=? WHERE id=?", (terminal_state, run["id"]))
    assert service.set_settings({"profile": "after_terminal"})["profile"] == "after_terminal"
    # The input provenance is immutable even when the idle catalog is changed.
    assert service.get_run(run["id"])["extra"]["runtime_settings"] == DEFAULT_SETTINGS


def test_submit_snapshot_and_status_cannot_replace_environment_provenance(setup):
    service, runtime, _, _, request = setup
    settings = service.set_settings({"profile": "original_profile", "linux_user": "original_user"})
    runtime.polled = {"state": "RUNNING", "runtime_settings": {"profile": "forged_profile"}}
    run = service.submit(request)
    assert run["extra"]["runtime_settings"] == settings
    service.tick()
    assert service.get_run(run["id"])["extra"]["runtime_settings"] == settings


@pytest.mark.parametrize("missing_snapshot", [False, True])
def test_queued_environment_mismatch_or_missing_snapshot_never_submits(setup, missing_snapshot):
    service, runtime, _, _, request = setup
    running = service.submit(request)
    queued = service.submit(request.model_copy(update={"submission_id": "snapshot-mismatch-queue"}))
    assert queued["state"] == "QUEUED"
    extra = queued["extra"]
    if missing_snapshot:
        extra.pop("runtime_settings")
    else:
        extra["runtime_settings"]["profile"] = "foreign_profile"
    service.store.execute("UPDATE runs SET extra=? WHERE id=?", (json.dumps(extra), queued["id"]))
    service.cancel(running["id"])
    service.tick()
    blocked = service.get_run(queued["id"])
    assert blocked["state"] == "BLOCKED"
    assert "环境快照缺失或与当前配置不一致，未提交" in blocked["message"]
    assert blocked["workflow_uuid"] is None
    assert len(runtime.submissions) == 1
    assert service.get_settings() == DEFAULT_SETTINGS


def test_settings_cannot_cross_the_inflight_submit_boundary(setup):
    from threading import Event

    service, runtime, _, _, request = setup
    entered, release = Event(), Event()
    original_submit = runtime.submit
    def slow_submit(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return original_submit(*args, **kwargs)
    runtime.submit = slow_submit
    other = Service(service.root, runtime=FakeRuntime())
    with ThreadPoolExecutor(max_workers=2) as pool:
        submission = pool.submit(service.submit, request)
        assert entered.wait(timeout=10)
        change = pool.submit(other.set_settings, {"profile": "unsafe_inflight_switch"})
        assert not change.done()
        release.set()
        run = submission.result(timeout=10)
        with pytest.raises(ValueError, match="待核对、排队或运行"):
            change.result(timeout=10)
    assert service.get_settings() == DEFAULT_SETTINGS
    assert run["extra"]["runtime_settings"] == DEFAULT_SETTINGS


def test_settings_win_before_submission_and_idle_facade_uses_the_new_snapshot(setup):
    from threading import Event

    service, runtime, _, _, request = setup
    other_runtime = FakeRuntime()
    other = Service(service.root, runtime=other_runtime)
    entered, release = Event(), Event()
    original_configure = other_runtime.configure
    def slow_configure(settings):
        entered.set()
        assert release.wait(timeout=10)
        original_configure(settings)
    other_runtime.configure = slow_configure
    with ThreadPoolExecutor(max_workers=2) as pool:
        change = pool.submit(other.set_settings, {"profile": "new_selected_profile"})
        assert entered.wait(timeout=10)
        submission = pool.submit(service.submit, request)
        assert not submission.done()
        release.set()
        settings = change.result(timeout=10)
        run = submission.result(timeout=10)
    assert settings["profile"] == "new_selected_profile"
    assert run["extra"]["runtime_settings"] == settings
    assert runtime.settings == settings
    assert len(runtime.submissions) == 1


def test_shutdown_prevents_environment_mutation_but_allows_unchanged_settings(setup):
    service = setup[0]
    other = Service(service.root, runtime=FakeRuntime())
    before = service.get_settings()
    assert service.begin_shutdown()["ready"] is True
    with pytest.raises(ServiceClosingError, match="正在停止"):
        other.set_settings({"profile": "while_stopping"})
    assert other.set_settings(before) == before
    assert other.get_settings() == before


def test_unknown_submission_cannot_be_reconciled_after_a_profile_switch(setup):
    service, runtime, _, _, request = setup
    service.set_settings({"profile": "original_live_profile"})
    runtime.submit_error = SubmissionUnknownError("ambiguous acceptance")
    run = service.submit(request)
    with pytest.raises(ValueError, match="待核对、排队或运行"):
        service.set_settings({"profile": "unrelated_empty_profile"})
    observed_profiles = []
    def reconcile(submission_id):
        observed_profiles.append(runtime.settings["profile"])
        return {"found": False, "state": "UNKNOWN"}
    runtime.reconcile = reconcile
    service.tick()
    assert observed_profiles == ["original_live_profile"]
    assert service.get_run(run["id"])["state"] == "UNKNOWN"
    assert service.get_settings()["profile"] == "original_live_profile"


def test_api_settings_rejects_pending_changes_and_accepts_identical_values(setup):
    service, runtime, _, _, request = setup
    service.submit(request)
    token = "test-runtime-settings-live-identity"
    client = TestClient(create_app(service, token=token))
    headers = {"Authorization": "Bearer " + token}
    rejected = client.patch("/settings", headers=headers, json={"profile": "foreign_profile"})
    assert rejected.status_code == 422
    assert "待核对、排队或运行" in rejected.json()["detail"]
    unchanged = client.patch("/settings", headers=headers, json=service.get_settings())
    assert unchanged.status_code == 200 and unchanged.json() == DEFAULT_SETTINGS
    assert len(runtime.submissions) == 1


@pytest.fixture
def fake_installer(monkeypatch):
    """Installation protocol only: never launch PowerShell or system changes."""
    record = {"state": "idle", "message": "isolated installation protocol fixture"}
    starts = []
    def start(root, settings):
        starts.append({"root": root, "settings": dict(settings)})
        record.update(state="running", pid=12345, process_started_at=123.0)
        return {"started": True, "pid": 12345}
    monkeypatch.setattr(installation, "status", lambda root: dict(record))
    monkeypatch.setattr(installation, "start", start)
    return record, starts, start


@pytest.mark.parametrize("pending_state", sorted(ACTIVE | {"QUEUED"}))
def test_installation_cannot_start_with_any_pending_task(setup, fake_installer, pending_state):
    service, runtime, _, _, request = setup
    run = service.submit(request)
    service.store.execute("UPDATE runs SET state=? WHERE id=?", (pending_state, run["id"]))
    with pytest.raises(ValueError, match="待核对、排队或运行"):
        Service(service.root, runtime=FakeRuntime()).install_runtime()
    assert fake_installer[1] == []
    assert len(runtime.submissions) == 1


def test_installation_start_atomically_excludes_submit_settings_and_shutdown(setup, fake_installer, monkeypatch):
    from threading import Event

    service, runtime, _, _, request = setup
    record, starts, start = fake_installer
    entered, release = Event(), Event()
    def slow_start(root, settings):
        entered.set()
        assert release.wait(timeout=10)
        return start(root, settings)
    monkeypatch.setattr(installation, "start", slow_start)
    other = Service(service.root, runtime=FakeRuntime())
    with ThreadPoolExecutor(max_workers=4) as pool:
        installing = pool.submit(service.install_runtime)
        assert entered.wait(timeout=10)
        submitting = pool.submit(other.submit, request)
        changing = pool.submit(other.set_settings, {"profile": "unsafe_during_installation"})
        stopping = pool.submit(other.begin_shutdown)
        assert not any(future.done() for future in (submitting, changing, stopping))
        release.set()
        assert installing.result(timeout=10)["started"] is True
        for future in (submitting, changing):
            with pytest.raises(ValueError, match="安装正在进行"):
                future.result(timeout=10)
        decision = stopping.result(timeout=10)
    assert decision["ready"] is False and decision["pending_run_ids"] == []
    assert "安装正在进行" in decision["message"]
    assert service.store.one("SELECT value FROM service_control WHERE key='quiesce'") is None
    assert record["state"] == "running" and len(starts) == 1
    assert not service.list_runs() and not runtime.submissions
    assert service.set_settings(DEFAULT_SETTINGS) == DEFAULT_SETTINGS


def test_inflight_submission_prevents_installation_start(setup, fake_installer):
    from threading import Event

    service, runtime, _, _, request = setup
    entered, release = Event(), Event()
    original_submit = runtime.submit
    def slow_submit(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return original_submit(*args, **kwargs)
    runtime.submit = slow_submit
    with ThreadPoolExecutor(max_workers=2) as pool:
        submitting = pool.submit(service.submit, request)
        assert entered.wait(timeout=10)
        installing = pool.submit(service.install_runtime)
        assert not installing.done()
        release.set()
        assert submitting.result(timeout=10)["state"] == "RUNNING"
        with pytest.raises(ValueError, match="待核对、排队或运行"):
            installing.result(timeout=10)
    assert fake_installer[1] == []


def test_installation_observes_settings_committed_under_the_same_lock(setup, fake_installer):
    from threading import Event

    service, runtime, _, _, _ = setup
    entered, release = Event(), Event()
    original_configure = runtime.configure
    def slow_configure(settings):
        entered.set()
        assert release.wait(timeout=10)
        original_configure(settings)
    runtime.configure = slow_configure
    other = Service(service.root, runtime=FakeRuntime())
    with ThreadPoolExecutor(max_workers=2) as pool:
        changing = pool.submit(service.set_settings, {"profile": "selected_before_installation"})
        assert entered.wait(timeout=10)
        installing = pool.submit(other.install_runtime)
        assert not installing.done()
        release.set()
        settings = changing.result(timeout=10)
        assert installing.result(timeout=10)["started"] is True
    assert fake_installer[1][0]["settings"] == settings


def test_shutdown_and_duplicate_installation_cannot_launch_an_extra_child(setup, fake_installer):
    service, _, _, _, _ = setup
    assert service.begin_shutdown()["ready"] is True
    with pytest.raises(ServiceClosingError, match="正在停止"):
        service.install_runtime()
    assert fake_installer[1] == []
    service.store.execute("DELETE FROM service_control WHERE key='quiesce'")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(service.install_runtime) for _ in range(2)]
        outcomes = []
        for future in futures:
            try:
                outcomes.append(future.result(timeout=10))
            except ValueError as exc:
                assert "安装正在进行" in str(exc)
    assert len(outcomes) == 1 and len(fake_installer[1]) == 1


def test_running_installer_suspends_queue_admission_until_its_status_is_terminal(setup, fake_installer):
    service, runtime, _, _, request = setup
    first = service.submit(request)
    queued = service.submit(request.model_copy(update={"submission_id": "wait-for-installer-exit"}))
    # Simulate a status left by an older/external launcher. The new managed
    # install endpoint itself rejects this overlap before it can begin.
    fake_installer[0].update(state="running")
    service.cancel(first["id"])
    service.tick()
    assert service.get_run(queued["id"])["state"] == "QUEUED"
    assert len(runtime.submissions) == 1
    fake_installer[0].update(state="failed")
    service.tick()
    assert service.get_run(queued["id"])["state"] == "RUNNING"
    assert len(runtime.submissions) == 2


def test_installation_http_routes_and_client_share_backend_admission(setup, fake_installer):
    service, runtime, _, _, request = setup
    token = "runtime-install-route-authentication-token"
    app = create_app(service, token=token)
    transport = TestClient(app)
    assert transport.post("/system/runtime/install").status_code == 401
    assert transport.get("/system/runtime/installation").status_code == 401
    client = BackendClient(service.root, start=False)
    client._http = TestClient(app, headers={"Authorization": "Bearer " + token})
    try:
        assert client.install_runtime()["started"] is True
        assert client.installation_status()["state"] == "running"
        with pytest.raises(ValueError, match="安装正在进行"):
            client.submit(request)
        with pytest.raises(ValueError, match="安装正在进行"):
            client.set_settings({"profile": "foreign_profile"})
        with pytest.raises(ValueError, match="安装正在进行"):
            client.install_runtime()
    finally:
        client.close()
    assert len(fake_installer[1]) == 1 and not runtime.submissions


def test_real_harmless_installer_child_identity_releases_admission_after_exit(setup, monkeypatch):
    import subprocess
    import sys

    if sys.platform != "win32":
        pytest.skip("The production launcher is Windows-specific")
    service, runtime, _, _, request = setup
    actual_popen = subprocess.Popen
    children = []
    def harmless_child(_command, **kwargs):
        # Exercise production start/status PID and birth bookkeeping only.
        # No PowerShell, WSL, package installer or machine change is invoked.
        child = actual_popen([sys.executable, "-c", "import time; time.sleep(20)"], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(installation.subprocess, "Popen", harmless_child)
    try:
        launched = service.install_runtime()
        status = service.installation_status()
        assert status["state"] == "running"
        assert launched["pid"] == status["pid"] == children[0].pid
        assert status["process_started_at"] > 0
        with pytest.raises(ValueError, match="安装正在进行"):
            service.submit(request)
        assert service.begin_shutdown()["ready"] is False
        children[0].terminate()
        children[0].wait(timeout=5)
        assert service.installation_status()["state"] == "failed"
        assert service.set_settings({"profile": "after_installer_exit"})["profile"] == "after_installer_exit"
        run = service.submit(request)
        assert run["state"] == "RUNNING" and len(runtime.submissions) == 1
        service.cancel(run["id"])
        assert service.begin_shutdown()["ready"] is True
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)


def test_import_and_export_preserve_real_bytes_and_manifest_hashes(setup, tmp_path):
    service, runtime, project, structure, _ = setup
    output = tmp_path / "real-existing.out"
    output.write_text("Program PWSCF\nconvergence has been achieved in 4 iterations\n! total energy = -10 Ry\nJOB DONE.\n", encoding="utf-8")
    imported = service.import_result(project["id"], structure.id, "qe", str(output))
    assert imported["state"] == "IMPORTED"
    assert imported["result"]["energy_ev"] < 0
    assert imported["result"]["metadata"]["structure_linkage"] == "user_declared_not_verified"
    assert not runtime.submissions
    target = tmp_path / "export.zip"
    service.export_project(project["id"], str(target))
    with zipfile.ZipFile(target) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["contains_full_aiida_repository"] is False
        for name, entry in manifest["files"].items():
            assert not name.startswith("/") and ".." not in name.split("/")
            value = archive.read(name)
            assert hashlib.sha256(value).hexdigest() == entry["sha256"]
            assert len(value) == entry["size_bytes"]
        assert archive.read("outputs/" + imported["extra"]["source_sha256"]) == output.read_bytes()


def test_api_requires_token_and_keeps_health_minimal(setup):
    service, _, project, structure, request = setup
    token = "test-only-long-random-token-0123456789"
    client = TestClient(create_app(service, token=token))
    assert client.get("/health").json().keys() == {"status", "version"}
    assert client.get("/projects").status_code == 401
    assert client.get("/system/health").status_code == 401
    assert client.post("/projects", json={"name": "unauthorized"}).status_code == 401
    headers = {"Authorization": "Bearer " + token}
    assert client.get("/projects", headers=headers).json()[0]["id"] == project["id"]
    assert client.get("/projects", headers={**headers, "Host": "attacker.example"}).status_code == 400
    assert client.post("/workflows/preview", headers=headers, json=request.model_dump(mode="json")).status_code == 200
    response = client.post("/workflows/submit", headers=headers, json=request.model_dump(mode="json"))
    assert response.status_code == 202
    run_id = response.json()["id"]
    assert client.get(f"/runs/{run_id}/events?after=-1", headers=headers).status_code == 422
    assert client.get("/runs/absent", headers=headers).status_code == 404
    assert client.patch("/settings", headers=headers, json={"unrecognized": True}).status_code == 422


def test_omitted_api_token_generates_auth_instead_of_disabling_it(setup):
    service = setup[0]
    app = create_app(service)
    assert len(app.state.token) >= 32
    assert TestClient(app).get("/projects").status_code == 401
