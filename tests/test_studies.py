"""Study lifecycle tests use a protocol fake, never claimed as QE validation."""
from __future__ import annotations

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from matwork.backend.api import create_app
from matwork.backend.runtime import SubmissionUnknownError
from matwork.backend.service import Service
from matwork.backend.studies import StudyRequest
from matwork.models import QESettings, WorkflowRequest
from matwork.science.structures import build_si_bulk


class StudyRuntime:
    """Fixture energies test scheduling only, not material physics."""
    def __init__(self, energies=None):
        self.calls = []
        self.cancelled = []
        self.energies = energies or [-20.0, -20.001, -20.0014, -20.0016]
        self.failed = False
        self.ambiguous = False

    def submit(self, request, bundle, assets):
        self.calls.append((request, bundle, assets))
        if self.ambiguous:
            raise SubmissionUnknownError("fixture ambiguous submission")
        return {"state": "RUNNING", "workflow_uuid": f"fixture-workflow-{len(self.calls) - 1}"}

    def poll(self, workflow_uuid):
        index = int(workflow_uuid.rsplit("-", 1)[1])
        if self.failed:
            return {"state": "FAILED", "workflow_uuid": workflow_uuid, "message": "fixture failure"}
        return {"state": "SUCCEEDED", "workflow_uuid": workflow_uuid,
            "result": {"engine": "qe", "energy_ev": self.energies[index], "scf_converged": True,
                       "execution_complete": True, "scientific_status": "passed"}}

    def cancel(self, workflow_uuid):
        self.cancelled.append(workflow_uuid)
        return {"state": "CANCELLED", "workflow_uuid": workflow_uuid}

    def reconcile(self, submission_id):
        return {"state": "UNKNOWN", "found": False}

    def health(self):
        return {"ready": False, "message": "fixture, not QE"}

    def configure(self, settings):
        pass


@pytest.fixture
def study_setup(tmp_path):
    runtime = StudyRuntime()
    service = Service(tmp_path / "data", runtime=runtime)
    project = service.create_project("Convergence fixture")
    structure = service.save_structure(project["id"], build_si_bulk(cubic=False))
    pseudo = tmp_path / "Si.UPF"
    pseudo.write_text('<UPF><PP_HEADER element="Si" functional="PBE" z_valence="4"/>'
        '<PP_MESH/><PP_LOCAL/><PP_RHOATOM/></UPF>', encoding="utf-8")
    workflow = WorkflowRequest(project_id=project["id"], structure_id=structure.id,
        qe=QESettings(pseudopotentials={"Si": str(pseudo)}))
    request = StudyRequest(workflow=workflow, values=[20.0, 30.0, 40.0, 50.0], energy_tolerance_ev_atom=.001)
    return service, runtime, request


def test_actual_requests_are_sequential_and_stop_after_two_thresholds(study_setup):
    service, runtime, request = study_setup
    record = service.create_study(request)
    assert record["state"] == "RUNNING" and len(runtime.calls) == 1
    assert runtime.calls[0][0].qe.ecutwfc_ry == 20 and runtime.calls[0][0].qe.ecutrho_ry == 160
    service.tick()
    assert len(runtime.calls) == 2 and service.get_study(record["id"])["state"] == "RUNNING"
    service.tick()
    assert len(runtime.calls) == 3
    service.tick()
    done = service.get_study(record["id"])
    assert done["state"] == "SUCCEEDED" and len(runtime.calls) == 3
    assert done["assessment"]["deltas_ev_atom"] == pytest.approx([.0005, .0002])
    assert all(point["run_id"] for point in done["points"])
    assert all(service.get_run(p["run_id"])["state"] == "SUCCEEDED" for p in done["points"])
    assert service.begin_shutdown()["ready"] is True


def test_persistent_across_facades_without_open_gui_and_no_duplicate_submission(study_setup):
    service, runtime, request = study_setup
    other = Service(service.root, runtime=runtime)
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(lambda s: s.create_study(request), (service, other)))
    assert records[0]["id"] == records[1]["id"] and len(runtime.calls) == 1
    for _ in range(3):
        other.tick()
    assert other.get_study(request.study_id)["state"] == "SUCCEEDED"
    assert len(runtime.calls) == 3
    with pytest.raises(ValueError, match="同一实验ID"):
        service.create_study(request.model_copy(update={"energy_tolerance_ev_atom": .002}))


def test_cancel_stops_future_points_and_cancels_actual_active_workflow(study_setup):
    service, runtime, request = study_setup
    service.create_study(request)
    record = service.cancel_study(request.study_id)
    assert record["state"] == "CANCELLED" and len(runtime.cancelled) == 1
    service.tick()
    assert len(runtime.calls) == 1


def test_failure_and_ambiguity_never_spawn_followup_jobs(study_setup):
    service, runtime, request = study_setup
    runtime.failed = True
    service.create_study(request)
    service.tick()
    assert service.get_study(request.study_id)["state"] == "FAILED"
    assert len(runtime.calls) == 1
    runtime.ambiguous = True
    second = request.model_copy(update={"study_id": "ambiguous-study-id"})
    record = service.create_study(second)
    assert record["state"] == "NEEDS_ATTENTION"
    for _ in range(3):
        service.tick()
    assert len(runtime.calls) == 2


def test_study_blocks_shutdown_install_and_settings_even_between_jobs(study_setup, monkeypatch):
    service, runtime, request = study_setup
    service.create_study(request)
    # Simulate an idle point boundary: the study itself still owns admission.
    run = service.list_runs()[0]
    service._update(run["id"], "SUCCEEDED", "fixture boundary", runtime.poll(run["workflow_uuid"]))
    assert service.begin_shutdown()["ready"] is False
    with pytest.raises(ValueError, match="活动收敛实验"):
        service.install_runtime()
    with pytest.raises(ValueError, match="活动收敛实验"):
        service.set_settings({"profile": "different-profile"})


def test_empty_or_nonconverged_energy_is_not_replaced_with_fake_data(study_setup, monkeypatch):
    service, runtime, request = study_setup
    service.create_study(request)
    monkeypatch.setattr(runtime, "poll", lambda uuid: {"state": "SUCCEEDED", "workflow_uuid": uuid,
        "result": {"energy_ev": None, "execution_complete": True, "scf_converged": False}})
    service.tick()
    assert service.get_study(request.study_id)["state"] == "FAILED" and len(runtime.calls) == 1


def test_crash_window_with_persisted_intent_reuses_same_ledger_submission(study_setup):
    service, runtime, request = study_setup
    service.create_study(request)
    raw = service.studies._get(request.study_id)
    raw.points[0].run_id = None  # death after Service.submit persisted, before Study saved its run ID
    service.studies._save(raw)
    service.tick()
    assert len(runtime.calls) == 1
    assert service.get_study(request.study_id)["points"][0]["run_id"] == service.list_runs()[0]["id"]
    service.tick()
    assert len(runtime.calls) == 2


def test_all_points_exhausted_never_relaxes_tolerance(study_setup):
    service, runtime, request = study_setup
    runtime.energies = [-20, -21, -22, -23]
    service.create_study(request)
    for _ in range(4):
        service.tick()
    record = service.get_study(request.study_id)
    assert record["state"] == "EXHAUSTED" and len(runtime.calls) == 4
    assert record["request"]["energy_tolerance_ev_atom"] == .001


@pytest.mark.parametrize("changes", [{"values": [30., 20., 40.]}, {"values": [20., 30.]},
    {"values": [float("nan"), 30., 40.]}, {"variable": "functional"},
    {"variable": "kpoints", "values": [[4, 4, 4], [6, 3, 6], [8, 8, 8]]}])
def test_invalid_scan_schema_refused_without_execution(study_setup, changes):
    service, runtime, request = study_setup
    with pytest.raises(ValidationError):
        StudyRequest.model_validate({**request.model_dump(), **changes})
    assert runtime.calls == []


def test_kmesh_requests_preserve_physics_and_all_other_parameters(study_setup):
    service, runtime, request = study_setup
    request = request.model_copy(update={"variable": "kpoints", "values": [[2, 2, 2], [3, 3, 3], [4, 4, 4]]})
    service.create_study(request)
    service.tick()
    assert [call[0].qe.kpoints for call in runtime.calls] == [(2, 2, 2), (3, 3, 3)]
    assert all(call[0].qe.ecutwfc_ry == 40 and call[0].qe.conv_thr_ry == 1e-8 for call in runtime.calls)


def test_export_and_project_backup_restore_keep_studies_read_only(study_setup, tmp_path):
    service, runtime, request = study_setup
    service.create_study(request)
    for _ in range(3):
        service.tick()
    exported = service.export_study(request.study_id, str(tmp_path / "study.json"))
    assert exported["run_count"] == 3
    assert json.loads((tmp_path / "study.json").read_text(encoding="utf-8"))["read_only"] is True
    archive = tmp_path / "project.zip"
    service.export_project(request.workflow.project_id, str(archive))
    with zipfile.ZipFile(archive) as package:
        assert "studies.json" in package.namelist()
    target_runtime = StudyRuntime()
    target = Service(tmp_path / "restored", runtime=target_runtime)
    restored_project = target.restore_project(str(archive))
    restored = target.list_studies(restored_project["id"])
    assert len(restored) == 1 and restored[0]["state"] == "RESTORED" and restored[0]["read_only"]
    assert restored[0]["points"][0]["run_id"] != service.get_study(request.study_id)["points"][0]["run_id"]
    target.tick()
    assert target_runtime.calls == []


def test_authenticated_study_api_contract_and_invalid_request(study_setup):
    service, runtime, request = study_setup
    token = "fixture-study-token-long-enough"
    client = TestClient(create_app(service, token))
    assert client.post("/studies", json=request.model_dump(mode="json")).status_code == 401
    headers = {"Authorization": "Bearer " + token}
    created = client.post("/studies", json=request.model_dump(mode="json"), headers=headers)
    assert created.status_code == 202 and created.json()["id"] == request.study_id
    assert len(client.get("/studies", headers=headers).json()) == 1
    assert client.post(f"/studies/{request.study_id}/cancel", headers=headers).json()["state"] == "CANCELLED"
