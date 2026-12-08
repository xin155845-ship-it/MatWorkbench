"""Protocol fixtures validate orchestration; they are never science benchmarks."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from matwork.backend.api import create_app
from matwork.backend.research import ResearchRequest
from matwork.backend.service import Service
from matwork.science.structures import build_si_bulk


class ResearchRuntime:
    def __init__(self):
        self.calls, self.cancelled = [], []
        self.failed = False

    def submit(self, request, bundle, assets):
        self.calls.append((request, bundle, assets))
        return {"state": "RUNNING", "workflow_uuid": f"fixture-{len(self.calls)}"}

    def poll(self, identity):
        number = int(identity.split("-")[-1])
        return {"state": "FAILED" if self.failed else "SUCCEEDED", "workflow_uuid": identity,
                "result": {"engine": self.calls[number - 1][0].engine, "energy_ev": -20 - number * .0001,
                           "execution_complete": True, "scf_converged": True, "scientific_status": "passed",
                           "metadata": {"unit_style": "metal"}}}

    def cancel(self, identity):
        self.cancelled.append(identity)
        return {"state": "CANCELLED", "workflow_uuid": identity}

    def configure(self, settings):
        pass

    def health(self):
        return {"ready": False, "message": "protocol fixture only"}


@pytest.fixture
def setup(tmp_path):
    runtime = ResearchRuntime()
    service = Service(tmp_path / "data", runtime=runtime)
    project = service.create_project("Research protocol fixture")
    pseudo = tmp_path / "Si.UPF"
    pseudo.write_text('<UPF><PP_HEADER element="Si" functional="PBE" z_valence="4"/>'
                      '<PP_MESH/><PP_LOCAL/><PP_RHOATOM/></UPF>', encoding="utf-8")
    service.register_asset(str(pseudo), "pseudopotential")
    potential = tmp_path / "Si.sw"
    potential.write_text("# UNITS: metal\nSi Si Si 2.1683 2.0951 1.8 21.0 1.2 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0\n")
    service.register_asset(str(potential), "potential")
    request = ResearchRequest(project_id=project["id"], question="研究Si体相的截断能与k点收敛")
    return service, runtime, request


def finish(service, identity, limit=20):
    for _ in range(limit):
        service.tick()
        value = service.get_research(identity)
        if value["state"] != "RUNNING":
            return value
    raise AssertionError("Protocol workflow did not terminate")


def test_preview_has_no_persistent_or_solver_side_effects_and_shows_budget(setup):
    service, runtime, request = setup
    plan = service.preview_research(request)
    assert plan["stages"] == ["cutoff", "kpoints", "calculation"]
    assert plan["max_calculations"] == 9 and len(plan["structure"]["sites"]) == 2
    assert not [c for c in plan["checks"] if c["level"] == "error"]
    assert service.list_structures(request.project_id) == [] and service.list_research() == []
    assert not runtime.calls


def test_full_plan_is_sequential_persistent_and_reported_without_duplicate_submissions(setup):
    service, runtime, request = setup
    plan = service.preview_research(request)
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(lambda _: service.create_research(plan), range(2)))
    assert records[0]["id"] == records[1]["id"] and len(runtime.calls) == 1
    assert service.begin_shutdown()["ready"] is False
    other = Service(service.root, runtime=runtime)
    value = finish(other, plan["id"])
    assert value["state"] == "SUCCEEDED" and len(runtime.calls) == 7
    assert value["report_error"] is None, value["report_error"]
    assert [c["stage"] for c in value["children"]] == ["cutoff", "kpoints", "calculation"]
    assert runtime.calls[-1][0].qe.ecutwfc_ry == 80 and runtime.calls[-1][0].qe.kpoints == (11, 11, 11)
    output = Path(value["output_directory"])
    assert (output / "报告.md").is_file() and (output / "kpoints.csv").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["actual_run_ids"]) == 7
    assert {"报告.md", "evidence.json", "ecutwfc_ry.csv", "kpoints.pdf"} <= set(manifest["sha256"])
    assert other.retry_research_report(plan["id"])["output_directory"] == str(output)
    assert service.begin_shutdown()["ready"] is True


def test_failed_scan_blocks_later_stages_and_keeps_evidence(setup):
    service, runtime, request = setup
    record = service.create_research(service.preview_research(request))
    runtime.failed = True
    result = finish(service, record["id"])
    assert result["state"] == "FAILED" and len(runtime.calls) == 1
    assert len(result["children"]) == 1 and result["output_directory"]


def test_cancel_prevents_future_stages_and_cancels_current_solver(setup):
    service, runtime, request = setup
    record = service.create_research(service.preview_research(request))
    result = service.cancel_research(record["id"])
    assert result["state"] == "CANCELLED" and runtime.cancelled
    service.tick()
    assert len(runtime.calls) == 1


def test_modified_plan_is_rejected_without_saving_structure(setup):
    service, runtime, request = setup
    plan = service.preview_research(request)
    plan["qe"]["ecutwfc_ry"] = 123
    with pytest.raises(ValueError, match="重新预览"):
        service.create_research(plan)
    assert not runtime.calls and not service.list_structures(request.project_id)


def test_missing_or_ambiguous_assets_are_blocking_and_not_silently_selected(setup, tmp_path):
    service, runtime, request = setup
    extra = tmp_path / "another.UPF"
    extra.write_text('<UPF><!-- distinct --><PP_HEADER element="Si" functional="PBE" z_valence="4"/>'
                     '<PP_MESH/><PP_LOCAL/><PP_RHOATOM/></UPF>')
    service.register_asset(str(extra), "pseudopotential")
    plan = service.preview_research(request)
    assert any(c["code"] == "RESEARCH_ASSET_SELECTION" for c in plan["checks"])
    with pytest.raises(ValueError):
        service.create_research(plan)
    assert not runtime.calls
    selected = plan["asset_candidates"][0]
    fixed = service.preview_research(request.model_copy(update={"asset_choices": {"pseudopotential:Si": selected["id"]}}))
    assert not [c for c in fixed["checks"] if c["level"] == "error"]
    assert fixed["qe"]["pseudopotentials"]["Si"] == selected["id"]


def test_existing_structure_is_preserved_even_when_text_suggests_smaller_geometry(setup):
    service, _, request = setup
    structure = service.save_structure(request.project_id, build_si_bulk())
    plan = service.preview_research(request.model_copy(update={"structure_id": structure.id}))
    assert plan["structure"] == structure.model_dump(mode="json")


def test_unsupported_nucleation_cannot_masquerade_as_completed_research(setup):
    service, runtime, request = setup
    plan = service.preview_research(request.model_copy(update={"question": "计算Si表面的成核速率"}))
    assert plan["unmet_requirements"]
    with pytest.raises(ValueError):
        service.create_research(plan)
    assert not runtime.calls


def test_md_temperature_is_applied_and_non_silicon_is_rejected(setup):
    service, runtime, request = setup
    plan = service.preview_research(request.model_copy(update={"question": "研究Si体相的300K分子动力学"}))
    assert plan["kind"] == "md_check" and plan["md"]["temperature_k"] == 300
    assert len(plan["structure"]["sites"]) == 64
    assert not [c for c in plan["checks"] if c["level"] == "error"]
    record = service.create_research(plan)
    result = finish(service, record["id"])
    assert result["state"] == "SUCCEEDED" and len(runtime.calls) == 2
    assert runtime.calls[1][0].md.timestep_fs == .5
    assert runtime.calls[1][0].md.production_steps == 2 * runtime.calls[0][0].md.production_steps
    unsupported = service.preview_research(request.model_copy(update={"question": "GaAs分子动力学"}))
    assert any(c["code"] == "RESEARCH_MD_SCOPE" for c in unsupported["checks"])


def test_research_api_requires_auth_and_exposes_plan_run_and_evidence(setup):
    service, _, request = setup
    client = TestClient(create_app(service, "research-fixture-token-long"))
    assert client.post("/research/preview", json=request.model_dump(mode="json")).status_code == 401
    headers = {"Authorization": "Bearer research-fixture-token-long"}
    response = client.post("/research/preview", headers=headers, json=request.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    started = client.post("/research", headers=headers, json=response.json())
    assert started.status_code == 202, started.text
    identity = started.json()["id"]
    assert client.get(f"/research/{identity}/evidence", headers=headers).json()["research"]["id"] == identity
    assert client.post(f"/research/{identity}/cancel", headers=headers).json()["state"] == "CANCELLED"


def test_project_export_and_restore_keeps_research_as_readonly_history(setup, tmp_path):
    service, runtime, request = setup
    original = service.create_research(service.preview_research(request))
    assert finish(service, original["id"])["state"] == "SUCCEEDED"
    archive = tmp_path / "research.zip"
    service.export_project(request.project_id, str(archive))
    target = Service(tmp_path / "restored", runtime=runtime)
    restored = target.restore_project(str(archive))
    records = target.list_research(restored["project_id"])
    assert len(records) == 1 and records[0]["state"] == "RESTORED" and records[0]["read_only"]
    assert records[0]["id"] != original["id"] and records[0]["output_directory"] is None
    assert len(target.research_evidence(records[0]["id"])["runs"]) == 7
    before = len(runtime.calls)
    target.tick()
    assert len(runtime.calls) == before


def test_budget_stop_and_environment_lock_are_persistent(setup):
    service, runtime, request = setup
    record = service.create_research(service.preview_research(request))
    with pytest.raises(ValueError, match="活动"):
        service.set_settings({"profile": "another_profile"})
    value = service.get_research(record["id"])
    value["created_at"] = "2000-01-01T00:00:00+00:00"
    service.research._save(value)
    service.tick()
    result = service.get_research(record["id"])
    assert result["state"] == "CANCELLED" and "预算" in result["message"]
    assert runtime.cancelled and len(runtime.calls) == 1


def test_target_property_outside_supported_workflow_is_not_silently_replaced(setup):
    service, runtime, request = setup
    plan = service.preview_research(request.model_copy(update={"question": "计算Si的带隙"}))
    assert any("目标物性" in text for text in plan["unmet_requirements"])
    with pytest.raises(ValueError):
        service.create_research(plan)
    assert not runtime.calls


def test_md_statistics_use_only_nve_and_preserve_energy_units():
    from matwork.science.research_report import analyze_md_run
    result = analyze_md_run({"request": {"md": {"timestep_fs": 1}}, "research_atom_count": 2,
        "result": {"metadata": {"unit_style": "metal", "phases": ["nvt", "nve"]},
                   "series": {"step": [0, 0, 1000, 2000], "total_energy_ev": [9999, -10, -9.998, -9.996],
                              "temperature_k": [9999, 299, 300, 301], "phase_index": [0, 1, 1, 1]}}})
    assert result["available"] and result["samples"] == 3 and result["duration_ps"] == 2
    assert result["energy_slope_ev_atom_ps"] == pytest.approx(.001)
    assert result["temperature_mean_k"] == 300 and result["sampling_convergence_verified"] is False


@pytest.mark.parametrize("phrase,expected", [("Si分子动力学，温度300K", 300.), ("Si分子动力学，在1e3K", 1000.)])
def test_explicit_md_temperatures_are_preserved(setup, phrase, expected):
    service, _, request = setup
    plan = service.preview_research(request.model_copy(update={"question": phrase}))
    assert plan["md"]["temperature_k"] == expected
    assert not [c for c in plan["checks"] if c["level"] == "error"]


def test_negative_temperature_is_not_silently_made_positive(setup):
    service, _, request = setup
    with pytest.raises(ValueError):
        service.preview_research(request.model_copy(update={"question": "Si分子动力学，温度-300K"}))


@pytest.mark.parametrize("question", ["研究Si，不要扫描k点", "研究Si，do not scan k-points", "研究Si，kpoints=4x4x4", "研究Si，ecutwfc=50eV", "研究Si，functional=PBEsol", "研究Si在300K的电子结构"])
def test_explicit_scientific_conditions_are_not_ignored_or_mistaken_for_geometry(setup, question):
    service, runtime, request = setup
    with pytest.raises(ValueError):
        service.preview_research(request.model_copy(update={"question": question}))
    assert not runtime.calls and not service.list_structures(request.project_id)


def test_md_text_units_and_phase_lengths_are_preserved(setup):
    service, _, request = setup
    plan = service.preview_research(request.model_copy(update={"question": "Si分子动力学300K，时间步0.002ps，平衡1000步、生产2000步"}))
    assert plan["md"]["timestep_fs"] == 2
    assert plan["md"]["equilibration_steps"] == 1000 and plan["md"]["production_steps"] == 2000
    assert len(plan["structure"]["sites"]) == 64
    assert not [c for c in plan["checks"] if c["level"] == "error"]


@pytest.mark.parametrize("phrase", ["Si分子动力学，时间步2", "Si分子动力学，模拟5000步", "Si分子动力学，时间步-2fs", "Si分子动力学，不要半时间步对照"])
def test_ambiguous_or_invalid_md_conditions_do_not_silently_run_defaults(setup, phrase):
    service, runtime, request = setup
    with pytest.raises(ValueError):
        service.preview_research(request.model_copy(update={"question": phrase}))
    assert not runtime.calls


@pytest.mark.parametrize("phrase", ["Si的AIMD研究", "研究Si的蒙特卡洛", "研究Si的DFT分子动力学"])
def test_unimplemented_methods_are_not_replaced_by_another_engine(setup, phrase):
    service, runtime, request = setup
    with pytest.raises(ValueError):
        service.preview_research(request.model_copy(update={"question": phrase}))
    assert not runtime.calls


def test_negated_relaxation_stays_scf_and_explicit_md_conflicts_fail(setup):
    from matwork.models import MDSettings
    service, _, request = setup
    plan = service.preview_research(request.model_copy(update={"question": "研究Si的数值收敛，不要弛豫"}))
    assert plan["final_calculation"] == "scf"
    for phrase in ("Si分子动力学400K", "Si分子动力学，时间步2fs", "Si分子动力学，平衡5000步"):
        with pytest.raises(ValueError, match="冲突"):
            service.preview_research(request.model_copy(update={"question": phrase, "md": MDSettings()}))


def test_global_relaxation_is_deferred_to_the_final_stage_and_explicit_mesh_is_a_start(setup):
    from matwork.models import QESettings
    service, _, request = setup
    plan = service.preview_research(request.model_copy(update={"question": "研究Si的截断与k点收敛并弛豫"}))
    assert plan["final_calculation"] == "relax" and not plan["unmet_requirements"]
    assert not [c for c in plan["checks"] if c["level"] == "error"]
    plan = service.preview_research(request.model_copy(update={"qe": QESettings(calculation="relax", kpoints=(8, 8, 8))}))
    assert plan["final_calculation"] == "relax" and plan["kpoint_values"][0] == [8, 8, 8]
    assert plan["qe"]["kpoints"] == [8, 8, 8]
    for calculation in ("vc-relax", "bands", "nscf"):
        with pytest.raises(ValueError):
            service.preview_research(request.model_copy(update={"qe": QESettings(calculation=calculation)}))
