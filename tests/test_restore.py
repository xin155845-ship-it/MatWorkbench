"""Real export/restore integration and adversarial archive boundaries."""
import hashlib
import json
import os
import sqlite3
import stat
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from matwork.backend import service as service_module
from matwork.backend.api import create_app
from matwork.backend.service import Service
from matwork.models import QESettings, WorkflowRequest, new_id
from matwork.science.structures import build_si_bulk


class BoundaryRuntime:
    def __init__(self):
        self.submitted = []
        self.polled = []
        self.cancelled = []

    def submit(self, request, bundle, assets):
        self.submitted.append(request.submission_id)
        return {"state": "RUNNING", "workflow_uuid": "original-aiida-workflow-uuid"}

    def poll(self, uuid):
        self.polled.append(uuid)
        raise AssertionError("Restored history must never be polled")

    def cancel(self, uuid):
        self.cancelled.append(uuid)
        raise AssertionError("Restored history must never control original workflows")


@pytest.fixture
def package(tmp_path):
    original = Service(tmp_path / "original", runtime=BoundaryRuntime())
    project = original.create_project("Si研究")
    root = build_si_bulk()
    original.save_structure(project["id"], root)
    child = root.model_copy(deep=True)
    child.id, child.parent_id, child.name = new_id(), root.id, "修订结构"
    original.save_structure(project["id"], child)
    asset = tmp_path / "Si.UPF"
    asset.write_text('<UPF><PP_HEADER element="Si" functional="PBE" z_valence="4"/><PP_MESH/><PP_LOCAL/><PP_RHOATOM/></UPF>', encoding="utf-8")
    request = WorkflowRequest(project_id=project["id"], structure_id=child.id, qe=QESettings(pseudopotentials={"Si": str(asset)}))
    running = original.submit(request)
    output = tmp_path / "existing-output.txt"
    output.write_text("Program PWSCF\nconvergence has been achieved in 4 iterations\n! total energy = -10 Ry\nJOB DONE.\n", encoding="utf-8")
    imported = original.import_result(project["id"], child.id, "qe", str(output))
    archive = tmp_path / "project.zip"
    original.export_project(project["id"], str(archive))
    target = Service(tmp_path / "restored", runtime=BoundaryRuntime())
    return original, target, archive, project, [root, child], [running, imported]


def archive_bytes(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def rewrite(source, target, mutate, update_hashes=True):
    entries = archive_bytes(source)
    mutate(entries)
    if update_hashes:
        manifest = json.loads(entries["manifest.json"])
        manifest["files"] = {name: {"sha256": hashlib.sha256(value).hexdigest(), "size_bytes": len(value)}
                             for name, value in entries.items() if name != "manifest.json"}
        entries["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    return target


def assert_catalog_untouched(service):
    assert service.list_projects() == []
    assert service.list_runs() == []
    assert service.list_assets() == []
    assert not list(service.root.glob(".restore-*"))


def test_restore_creates_isolated_structure_versions_and_readonly_history(package):
    original, target, archive, project, structures, old_runs = package
    restored = target.restore_project(str(archive))
    assert restored["id"] == restored["project_id"] != project["id"]
    assert restored["name"] == "Si研究（恢复）"
    assert restored["structures"] == 2 and restored["historical_runs"] == 2 and restored["assets"] == 1
    revisions = target.list_structures(restored["id"])
    assert {s.id for s in revisions}.isdisjoint({s.id for s in structures})
    first = next(s for s in revisions if s.parent_id is None)
    second = next(s for s in revisions if s.parent_id is not None)
    assert second.parent_id == first.id
    assert [s.atom_id for s in second.sites] == [s.atom_id for s in structures[1].sites]
    runs = target.list_runs(restored["id"])
    assert {run["state"] for run in runs} == {"IMPORTED"}
    assert {run["extra"]["original_state"] for run in runs} == {"RUNNING", "IMPORTED"}
    assert all(run["workflow_uuid"] is None and run["read_only"] is True for run in runs)
    historical = next(run for run in runs if run["extra"]["original_state"] == "RUNNING")
    assert historical["extra"]["original_workflow_uuid"] == "original-aiida-workflow-uuid"
    assert target.submit(WorkflowRequest.model_validate(historical["request"]))["id"] == historical["id"]
    target.tick()
    for run in runs:
        assert target.cancel(run["id"])["state"] == "IMPORTED"
    assert not target.runtime.submitted and not target.runtime.polled and not target.runtime.cancelled
    real_result = next(run for run in runs if run["result"])
    assert real_result["result"]["energy_ev"] == old_runs[1]["result"]["energy_ev"]
    assert real_result["result"]["metadata"]["scientific_values_recomputed"] is False
    audit = Path(restored["audit_path"])
    assert audit.is_relative_to(target.root)
    assert (audit / "source.zip").read_bytes() == archive.read_bytes()
    receipt = json.loads((audit / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["restored_run_execution_enabled"] is False
    assert len(receipt["run_id_map"]) == 2
    assert target.events(historical["id"])[-1]["type"] == "RESTORED_IMPORTED"


@pytest.mark.skipif(os.name != "nt", reason="Windows native directory publication error contract")
@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_restore_recovers_from_transient_directory_publication_lock(package, monkeypatch, winerror):
    _, target, archive, *_ = package
    original_replace = service_module.os.replace
    calls, delays = [], []

    def replace(source, destination):
        calls.append((Path(source), Path(destination)))
        if len(calls) == 1:
            error = PermissionError("simulated transient Windows directory lock")
            error.winerror = winerror
            raise error
        return original_replace(source, destination)

    monkeypatch.setattr(service_module.os, "replace", replace)
    monkeypatch.setattr(service_module.time, "sleep", delays.append)
    restored = target.restore_project(str(archive))
    assert len(calls) == 2 and delays == [0.05]
    assert calls[0] == calls[1]
    assert len(target.list_projects()) == 1
    assert len(target.list_structures(restored["project_id"])) == 2
    assert {run["state"] for run in target.list_runs()} == {"IMPORTED"}
    assert Path(restored["audit_path"], "receipt.json").is_file()
    assert len(list((target.root / "restored_projects").iterdir())) == 1
    assert not list(target.root.glob(".restore-*"))


@pytest.mark.skipif(os.name != "nt", reason="Windows native directory publication error contract")
@pytest.mark.parametrize("winerror", [5, 32, 33, 2, None])
def test_restore_publication_failure_preserves_catalog_and_audit_rollback(package, monkeypatch, winerror):
    _, target, archive, *_ = package
    original_bytes = archive.read_bytes()
    calls, delays = [], []
    error = PermissionError("simulated persistent Windows directory publication failure")
    if winerror is not None:
        error.winerror = winerror

    def replace(source, destination):
        calls.append((Path(source), Path(destination)))
        raise error

    monkeypatch.setattr(service_module.os, "replace", replace)
    monkeypatch.setattr(service_module.time, "sleep", delays.append)
    with pytest.raises(PermissionError) as failure:
        target.restore_project(str(archive))
    assert failure.value is error
    retryable = winerror in {5, 32, 33}
    assert len(calls) == (6 if retryable else 1)
    assert delays == ([0.05, 0.10, 0.20, 0.40, 0.60] if retryable else [])
    assert sum(delays) <= 2
    assert_catalog_untouched(target)
    assert list(target.asset_root.iterdir()) == []
    assert list((target.root / "restored_projects").iterdir()) == []
    assert archive.read_bytes() == original_bytes


def test_restore_deduplicates_assets_and_reexport_remains_restorable(package, tmp_path):
    original, target, archive, project, structures, old_runs = package
    first = target.restore_project(str(archive))
    second = target.restore_project(str(archive))
    assert first["id"] != second["id"]
    assert len(target.list_assets()) == 1
    assert target.list_assets()[0]["license_text"] == original.list_assets()[0]["license_text"]
    again = tmp_path / "reexport.zip"
    target.export_project(first["id"], str(again))
    other = Service(tmp_path / "third-catalog", runtime=BoundaryRuntime())
    assert other.restore_project(str(again))["historical_runs"] == 2


@pytest.mark.parametrize("name", ["../escape.txt", "C:/escape.txt", "outputs/hash:stream", "outputs\\escape", "outputs/../escape", "NUL.txt"])
def test_restore_rejects_unsafe_paths_before_catalog_mutation(package, tmp_path, name):
    _, target, archive, *_ = package
    bad = rewrite(archive, tmp_path / "unsafe.zip", lambda entries: entries.update({name: b"bad"}))
    # On Windows ZipFile canonicalizes a backslash while writing; its mismatch
    # with the manifest must still be rejected before touching the catalog.
    with pytest.raises(ValueError, match="不安全|manifest"):
        target.restore_project(str(bad))
    assert_catalog_untouched(target)


def test_restore_rejects_symlinks_and_duplicate_names(package, tmp_path):
    _, target, archive, *_ = package
    bad = tmp_path / "symlink.zip"
    bad.write_bytes(archive.read_bytes())
    link = zipfile.ZipInfo("assets/link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(bad, "a") as out:
        out.writestr(link, "../../outside")
    with pytest.raises(ValueError, match="链接"):
        target.restore_project(str(bad))
    duplicate = tmp_path / "duplicate.zip"
    duplicate.write_bytes(archive.read_bytes())
    with pytest.warns(UserWarning, match="Duplicate"):
        with zipfile.ZipFile(duplicate, "a") as out:
            out.writestr("project.json", b"{}")
    with pytest.raises(ValueError, match="重复"):
        target.restore_project(str(duplicate))
    assert_catalog_untouched(target)


def test_restore_requires_full_manifest_match_and_compatible_schema(package, tmp_path):
    _, target, archive, *_ = package
    tampered = rewrite(archive, tmp_path / "tampered.zip", lambda e: e.update({"project.json": b"{}"}), update_hashes=False)
    with pytest.raises(ValueError, match="SHA-256"):
        target.restore_project(str(tampered))
    def future(entries):
        manifest = json.loads(entries["manifest.json"])
        manifest["schema_version"] = "999.0"
        entries["manifest.json"] = json.dumps(manifest).encode()
    unsupported = rewrite(archive, tmp_path / "future.zip", future)
    with pytest.raises(ValueError, match="版本不兼容"):
        target.restore_project(str(unsupported))
    assert_catalog_untouched(target)


def test_restore_rejects_compression_bombs_and_resource_limit_overruns(package, tmp_path, monkeypatch):
    import matwork.backend.service as module
    _, target, archive, *_ = package
    zeros = b"0" * (2 * 1024 ** 2)
    digest = hashlib.sha256(zeros).hexdigest()
    bomb = rewrite(archive, tmp_path / "bomb.zip", lambda entries: entries.update({"outputs/" + digest: zeros}))
    with pytest.raises(ValueError, match="压缩炸弹"):
        target.restore_project(str(bomb))
    monkeypatch.setattr(module, "RESTORE_MAX_FILE", 100)
    with pytest.raises(ValueError, match="单文件"):
        target.restore_project(str(archive))
    monkeypatch.setattr(module, "RESTORE_MAX_FILE", 256 * 1024 ** 2)
    monkeypatch.setattr(module, "RESTORE_MAX_TOTAL", archive.stat().st_size + 1)
    with pytest.raises(ValueError, match="解压总量"):
        target.restore_project(str(archive))
    monkeypatch.setattr(module, "RESTORE_MAX_TOTAL", 2 * 1024 ** 3)
    monkeypatch.setattr(module, "RESTORE_MAX_ENTRIES", 2)
    with pytest.raises(ValueError, match="条目数量"):
        target.restore_project(str(archive))
    assert_catalog_untouched(target)


def test_restore_semantic_cycle_and_missing_assets_are_rejected_atomically(package, tmp_path):
    _, target, archive, *_ = package
    def cycle(entries):
        structures = json.loads(entries["structures.json"])
        structures[0]["parent_id"] = structures[1]["id"]
        structures[1]["parent_id"] = structures[0]["id"]
        entries["structures.json"] = json.dumps(structures).encode()
    bad = rewrite(archive, tmp_path / "cycle.zip", cycle)
    with pytest.raises(ValueError, match="循环"):
        target.restore_project(str(bad))
    def remove_asset(entries):
        del entries[next(name for name in entries if name.startswith("assets/"))]
    missing = rewrite(archive, tmp_path / "missing.zip", remove_asset)
    with pytest.raises(ValueError, match="资产不完整"):
        target.restore_project(str(missing))
    assert_catalog_untouched(target)


def test_restore_rejects_nonfinite_json_values_even_in_freeform_metadata(package, tmp_path):
    _, target, archive, *_ = package
    def overflow(entries):
        structures = json.loads(entries["structures.json"])
        structures[0]["metadata"]["untrusted"] = "OVERFLOW_SENTINEL"
        entries["structures.json"] = json.dumps(structures).replace('"OVERFLOW_SENTINEL"', '1e999').encode()
    malicious = rewrite(archive, tmp_path / "overflow.zip", overflow)
    with pytest.raises(ValueError, match="有限范围"):
        target.restore_project(str(malicious))
    assert_catalog_untouched(target)


def test_restore_database_failure_rolls_back_catalog_and_new_asset_files(package):
    _, target, archive, *_ = package
    target.store.execute("CREATE TRIGGER fail_restore BEFORE INSERT ON projects BEGIN SELECT RAISE(ABORT,'test failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        target.restore_project(str(archive))
    assert_catalog_untouched(target)
    assert list(target.asset_root.iterdir()) == []
    assert list((target.root / "restored_projects").iterdir()) == []


def test_restore_api_requires_auth_and_returns_new_project_counts(package):
    _, target, archive, *_ = package
    client = TestClient(create_app(target, token="long-restore-protocol-test-token"))
    assert client.post("/projects/restore", json={"path": str(archive)}).status_code == 401
    response = client.post("/projects/restore", headers={"Authorization": "Bearer long-restore-protocol-test-token"}, json={"path": str(archive)})
    assert response.status_code == 201
    assert response.json()["structures"] == 2
    assert response.json()["historical_runs"] == 2
    assert response.json()["warnings"]
