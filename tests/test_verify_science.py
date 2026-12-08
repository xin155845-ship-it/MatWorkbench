"""Verification report contracts only; no scientific engine/task is executed."""
import copy
import importlib.util
import json
import time
import zipfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from matwork.models import InputBundle, MDSettings, WorkflowRequest

SOURCE = Path(__file__).resolve().parents[1] / "scripts" / "verify_science.py"
SPEC = importlib.util.spec_from_file_location("verify_science_contract", SOURCE)
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


def runtime_identity(digest="a" * 64):
    return {"package_version": "0.1.0", "wheel_sha256": digest, "manifest_wheel_sha256": digest,
            "manifest_matches_installed_wheel": True, "python_executable": "/opt/matwork/venv/bin/python",
            "module_path": "/opt/matwork/venv/lib/python3.12/site-packages/matwork/__init__.py",
            "manifest_path": "/opt/matwork/venv/.matwork-runtime.json", "installed_at": "protocol fixture",
            "dependencies": {"aiida-core": "contract-version"}}


def test_wheel_identity_hashes_actual_archive_and_rejects_different_windows_sources(tmp_path):
    wheel = tmp_path / "matworkbench-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("matwork/__init__.py", "# contract fixture, not released source\n")
        archive.writestr("matworkbench-0.1.0.dist-info/METADATA", "Name: matworkbench\nVersion: 0.1.0\n")
    identity = verifier.wheel_identity(wheel)
    assert identity["sha256"] == verifier.file_identity(wheel)["sha256"]
    windows = {"package_version": "0.1.0", "distribution_version": "0.1.0",
               "python_source_sha256": identity["python_source_sha256"]}
    verifier.verify_windows_wheel(windows, identity)
    windows["python_source_sha256"] = {"matwork/__init__.py": "wrong bytes"}
    with pytest.raises(ValueError, match="sources differ"):
        verifier.verify_windows_wheel(windows, identity)


@pytest.mark.parametrize("patch", [
    {"wheel_sha256": "b" * 64}, {"manifest_wheel_sha256": "b" * 64},
    {"manifest_matches_installed_wheel": "true"}, {"package_version": "0.0.0"},
    {"module_path": ""}, {"dependencies": {}},
])
def test_runtime_identity_requires_actual_pip_and_manifest_agreement(patch):
    identity = {**runtime_identity(), **patch}
    with pytest.raises(ValueError):
        verifier.verify_runtime_identity({"runtime": {"runtime_identity": identity}},
                                         {"sha256": "a" * 64, "package_version": "0.1.0"})


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    pseudo, potential = tmp_path / "pseudo.fixture", tmp_path / "potential.fixture"
    pseudo.write_text("contract-only; never passed to an engine", encoding="utf-8")
    potential.write_text("contract-only; never passed to an engine", encoding="utf-8")
    args = Namespace(data_dir=tmp_path / "data", wheel=tmp_path / "release.fixture.whl", pseudo=pseudo,
                     potential=potential, report=tmp_path / "contract-report.json", timeout=1)
    wheel = {"sha256": "a" * 64, "package_version": "0.1.0", "python_source_sha256": {"fixture": "a"}}
    monkeypatch.setattr(verifier, "windows_identity", lambda: {"package_version": "0.1.0",
        "distribution_version": "0.1.0", "python_source_sha256": {"fixture": "a"}})
    monkeypatch.setattr(verifier, "wheel_identity", lambda path: copy.deepcopy(wheel))
    class Client:
        def __init__(self):
            self.stage = ""
            self.closed = False
            self.projects = []
            self.submissions = []
            self.cancelled = []

        def health(self):
            if self.stage == "health":
                raise ConnectionError("contract health failure")
            return {"runtime": {"ready": True, "runtime_identity": runtime_identity()}}

        def create_project(self, name):
            self.projects.append(name)
            return {"id": "contract-project"}

        def save_structure(self, project, structure):
            return structure

        def preview(self, request):
            if self.stage == "preview":
                raise ValueError("contract preview failure")
            return InputBundle(engine=request.engine, files={}, checks=[])

        def submit(self, request):
            self.submissions.append(request)
            if self.stage == "submit":
                raise ConnectionError("contract ambiguous response; do not resubmit")
            return {"id": "contract-run", "state": "RUNNING", "scientific_status": "not_checked"}

        def get_run(self, run_id):
            raise ConnectionError("contract monitor failure")

        def cancel(self, run_id):
            self.cancelled.append(run_id)
            if self.stage == "cancel":
                raise ConnectionError("contract cancellation response unknown")
            return {"id": run_id, "state": "CANCELLING"}

        def close(self):
            self.closed = True
    client = Client()
    monkeypatch.setattr(verifier, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda seconds: None))
    return args, client


@pytest.mark.parametrize("stage", ["health", "preview", "submit", "monitor"])
def test_each_failure_is_recorded_before_exit_without_inventing_success(protocol, stage):
    args, client = protocol
    client.stage = stage
    assert verifier.run_verification(args, client_factory=lambda root: client) == 1
    report = json.loads(args.report.read_text(encoding="utf-8"))
    assert report["status"] == "failed" and report["integration_passed"] is False
    assert report["error"]["type"] and report["error"]["stage"]
    assert report["completed_at"] and client.closed
    if stage == "submit":
        assert len(client.submissions) == 1
        assert report["cases"][0]["request"]["submission_id"] == client.submissions[0].submission_id
    if stage == "monitor":
        assert report["runs"][0]["state"] == "RUNNING"
    assert not client.cancelled


@pytest.mark.parametrize("cancel_error", [False, True])
def test_timeout_preserves_running_record_and_never_assumes_cancellation(protocol, monkeypatch, cancel_error):
    args, client = protocol
    client.stage = "cancel" if cancel_error else ""
    clock = iter([0.0, 2.0])
    monkeypatch.setattr(verifier.time, "monotonic", lambda: next(clock))
    assert verifier.run_verification(args, client_factory=lambda root: client) == 1
    report = json.loads(args.report.read_text(encoding="utf-8"))
    assert report["status"] == "failed" and report["error"]["type"] == "TimeoutError"
    cancellation = report["cases"][0]["cancellation"]
    assert cancellation["requested"] is True and cancellation["confirmed"] is False
    assert report["runs"][0]["state"] == ("RUNNING" if cancel_error else "CANCELLING")
    assert client.cancelled == ["contract-run"]
    assert report["integration_passed"] is False


def test_installed_wheel_mismatch_is_reported_before_project_or_calculation(protocol):
    args, client = protocol
    client.health = lambda: {"runtime": {"ready": True, "runtime_identity": runtime_identity("b" * 64)}}
    assert verifier.run_verification(args, client_factory=lambda root: client) == 1
    report = json.loads(args.report.read_text(encoding="utf-8"))
    assert report["status"] == "failed" and report["health"]["runtime"]["runtime_identity"]["wheel_sha256"] == "b" * 64
    assert not client.projects and not client.submissions


def test_success_label_without_real_retrieved_evidence_is_rejected():
    request = WorkflowRequest(project_id="contract-project", structure_id="contract-structure")
    run = {"state": "SUCCEEDED", "scientific_status": "passed", "workflow_uuid": "11111111-1111-4111-8111-111111111111",
           "submission_id": request.submission_id, "structure_id": request.structure_id, "engine": "qe",
           "result": {"execution_complete": True, "scientific_status": "passed", "energy_ev": -1.0,
                      "scf_converged": True, "metadata": {"execution_evidence": {
                          "returncode": 0, "timed_out": False, "cancelled": False, "memory_exceeded": False}}}}
    with pytest.raises(ValueError, match="retrieved provenance"):
        verifier.verify_run_evidence(run, request)
    run["read_only"] = True
    with pytest.raises(RuntimeError, match="new, solver-checked"):
        verifier.verify_run_evidence(run, request)


def md_protocol_evidence():
    from matwork.science.parsers import parse_lammps

    # Parser/evidence contract fixture only; these are never claimed as an
    # engine execution or scientific validation result.
    log = """LAMMPS (protocol fixture)
MATWORK_UNITS metal
MATWORK_PHASE minimize
Step Temp PotEng
0 0 -10
1 0 -11
Loop time of 0.1 on 1 procs
Stopping criterion = force tolerance
MATWORK_PHASE nvt
Step Temp PotEng
0 300 -10
100 301 -9.9
Loop time of 0.1 on 1 procs
MATWORK_PHASE nve
Step Temp PotEng
100 301 -9.9
200 300 -10
Loop time of 0.1 on 1 procs
MATWORK_EXECUTION_COMPLETE
"""
    request = WorkflowRequest(project_id="contract-project", structure_id="contract-structure", engine="lammps",
                              md=MDSettings(mode="nvt_nve", equilibration_steps=100, production_steps=100))
    parsed = parse_lammps(log).model_dump()
    parsed["metadata"]["execution_evidence"] = {"returncode": 0, "timed_out": False, "cancelled": False, "memory_exceeded": False}
    workflow_uuid = str(uuid4())
    run = {"state": "SUCCEEDED", "scientific_status": parsed["scientific_status"], "workflow_uuid": workflow_uuid,
           "submission_id": request.submission_id, "structure_id": request.structure_id, "engine": "lammps", "result": parsed,
           "stdout_tail": log, "artifact_source": {"backend": "aiida", "workflow_uuid": workflow_uuid,
               "scope": "terminated_calcjob_retrieved_log_excerpt", "calcjob_uuid": str(uuid4()), "retrieved_uuid": str(uuid4()),
               "files": {"stdout_tail": {"repository_path": "engine.stdout", "size_bytes": len(log.encode())}}}}
    return request, run


def test_md_warning_is_valid_integration_evidence_without_scientific_quality_claim():
    request, run = md_protocol_evidence()
    assert run["result"]["scientific_status"] == "warning"
    verifier.verify_run_evidence(run, request)
    assert run["result"]["metadata"]["sampling_convergence_checked"] is False


@pytest.mark.parametrize("field,value", [
    ("fatal_error", True), ("nonfinite_thermo", True), ("completion_sentinel", False),
    ("unit_style", "real"), ("phases", ["minimize", "nvt"]),
])
def test_md_warning_cannot_hide_incomplete_or_invalid_execution(field, value):
    request, run = md_protocol_evidence()
    run["result"]["metadata"][field] = value
    with pytest.raises(ValueError):
        verifier.verify_run_evidence(run, request)


@pytest.mark.parametrize("field,value", [
    ("phase_index", [0, 0, 1, 1, 1, 1]),
    ("temperature_k", [0, 0, 300, 301, 301, float("nan")]),
    ("potential_energy_ev", [-10, -11, -10, -9.9, -9.9]),
])
def test_md_requires_actual_aligned_final_nve_thermo(field, value):
    request, run = md_protocol_evidence()
    run["result"]["series"][field] = value
    with pytest.raises(ValueError):
        verifier.verify_run_evidence(run, request)


def test_qe_warning_remains_rejected_for_this_scf_case():
    request, run = md_protocol_evidence()
    request.engine = "qe"
    run["engine"] = "qe"
    with pytest.raises(RuntimeError):
        verifier.verify_run_evidence(run, request)


@pytest.mark.parametrize("value", [None, False])
def test_md_requires_explicit_minimization_termination(value):
    request, run = md_protocol_evidence()
    run["result"]["ionic_converged"] = value
    with pytest.raises(ValueError, match="minimization termination"):
        verifier.verify_run_evidence(run, request)


@pytest.mark.parametrize("steps", [
    [0, 1, 0, 100, 100, 199],  # truncated final NVE step
    [0, 1, 0, 99, 100, 200],   # truncated NVT phase
    [0, 1, 1, 100, 100, 200],  # no initial zero-step evidence
    [0, 1, 0, 100, 101, 200],  # NVE starts after the requested boundary
    [0, 1, 0, 100, 100, 100],  # no actual NVE progression
    [0, 1, 0, 100, 100],       # missing aligned thermo step
    [0, 1, 0, 100, 100, float("nan")],
    [1, 0, 0, 100, 100, 200],  # minimization rows regress
])
def test_md_rejects_partial_misaligned_or_regressing_phase_steps(steps):
    request, run = md_protocol_evidence()
    run["result"]["series"]["step"] = steps
    with pytest.raises(ValueError):
        verifier.verify_run_evidence(run, request)


def test_md_rejects_phase_reordering_and_unrecognized_warning():
    request, run = md_protocol_evidence()
    run["result"]["series"]["phase_index"] = [0, 1, 0, 1, 2, 2]
    with pytest.raises(ValueError, match="aligned thermo"):
        verifier.verify_run_evidence(run, request)
    request, run = md_protocol_evidence()
    run["result"]["warnings"].append("another unreviewed warning")
    with pytest.raises(ValueError, match="unrecognized scientific"):
        verifier.verify_run_evidence(run, request)
