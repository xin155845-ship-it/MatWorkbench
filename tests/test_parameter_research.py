"""Visible research queries, independent retrieval, request scope and exports."""
import copy
import json
import threading

import httpx
import pytest
from test_ai_research import CROSSREF, MANUAL, install

from matwork.ai.connections import AICancelled, AIClient, profile_from_preset
from matwork.ai.operations import suggest_qe_parameters
from matwork.ai.parameter_research import (
    PARAMETER_SCOPES,
    convergence_trials,
    export_parameter_record,
    parameter_query,
    retrieve_parameter_sources,
    safe_source_url,
    scoped_parameter_client,
    source_citation,
)
from matwork.ai.provider import AIProviderError
from matwork.ai.research import ResearchClient
from matwork.models import QESettings
from matwork.science.structures import build_si_bulk, build_si_slab


def response(request):
    if request.url.host != "api.crossref.org":
        return httpx.Response(200, text=MANUAL)
    if request.url.path.startswith("/works/"):
        return httpx.Response(200, json={"message": {"DOI": request.url.path[len("/works/"):],
            "title": ["Synthetic DFT method reference, not an actual result"], "published": {"date-parts": [[2020]]}}})
    document = copy.deepcopy(CROSSREF)
    for item in document["message"]["items"]:
        item["title"] = ["Synthetic density-functional research " + item["title"][0]]
    return httpx.Response(200, json=document)


def test_local_query_covers_vague_goals_and_preserves_explicit_search():
    structure = build_si_bulk()
    assert parameter_query("帮我查硅的k点，别改截断能", structure).startswith("Si Quantum ESPRESSO")
    exact = "GaAs surface Quantum ESPRESSO plane wave cutoff k point convergence"
    assert parameter_query(exact, structure) == exact
    assert "HSE06" in parameter_query("研究HSE06的截断能", structure)


@pytest.mark.parametrize("question", ["", " ", "x\0y", "x" * 2001, None])
def test_invalid_goals_rejected_before_query(question):
    with pytest.raises(ValueError):
        parameter_query(question, build_si_bulk())


def test_actual_retrieval_preserves_paper_doi_links_and_manual(monkeypatch):
    install(monkeypatch, response)
    bundle = retrieve_parameter_sources("Si cutoff convergence", ResearchClient(network_enabled=True))
    assert len(bundle.evidence) == 11
    paper = next(source for source in bundle.evidence if source.doi == "10.1234/fixture-meta")
    assert paper.url == "https://doi.org/10.1234/fixture-meta" and paper.kind == "metadata"
    assert bundle.evidence[-1].kind == "official_manual"
    assert "A Fixture" in source_citation(paper)


def test_crossref_failure_still_retrieves_fixed_manual_without_fabricated_papers(monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(503) if request.url.host == "api.crossref.org" else httpx.Response(200, text=MANUAL)
    install(monkeypatch, handler)
    bundle = retrieve_parameter_sources("Si cutoff", ResearchClient(network_enabled=True))
    assert len(calls) == 4 and all(source.kind == "official_manual" for source in bundle.evidence)
    assert len(bundle.evidence) == 7 and any("Crossref" in warning for warning in bundle.warnings)
    assert all("authorization" not in call.headers for call in calls)


def test_all_source_failures_remain_an_empty_result(monkeypatch):
    install(monkeypatch, lambda request: httpx.Response(503))
    bundle = retrieve_parameter_sources("Si cutoff", ResearchClient(network_enabled=True))
    assert bundle.evidence == [] and any("也未取得" in warning for warning in bundle.warnings)


def test_network_permission_is_not_bypassed_by_manual_fallback(monkeypatch):
    install(monkeypatch, lambda request: pytest.fail("Network must remain off"))
    with pytest.raises(AIProviderError, match="尚未启用"):
        retrieve_parameter_sources("Si cutoff", ResearchClient())


def test_cancellation_does_not_fall_back_or_issue_more_requests(monkeypatch):
    event = threading.Event()
    event.set()
    install(monkeypatch, lambda request: pytest.fail("Cancelled retrieval must not fetch"))
    with pytest.raises(AICancelled):
        retrieve_parameter_sources("Si cutoff", ResearchClient(network_enabled=True), cancel_event=event)


def test_long_request_is_a_copy_and_preserves_original_settings_and_auth_gate():
    client = AIClient(profile_from_preset("deepseek", model="deepseek-v4-pro", external_network_enabled=True))
    before = client.profile.model_dump()
    result = scoped_parameter_client(client, allow_data=True, extended=True)
    assert result is not client and result.profile.max_output_tokens == 16384 and result.profile.timeout_seconds == 240
    assert PARAMETER_SCOPES <= set(result.profile.allowed_scopes)
    assert client.profile.model_dump() == before
    denied = AIClient(client.profile.model_copy(update={"external_network_enabled": False}))
    with pytest.raises(AIProviderError, match="外部网络"):
        scoped_parameter_client(denied, allow_data=True, extended=True)
    with pytest.raises(AIProviderError, match="勾选"):
        scoped_parameter_client(client, allow_data=False, extended=True)


@pytest.mark.parametrize("url,expected", [
    ("https://doi.org/10.1234/source", True), ("https://www.quantum-espresso.org/Doc/INPUT_PW.html", True),
    ("javascript:alert(1)", False), ("file:///private/data", False), ("https://key@host.example/path", False),
    ("https://host.example:99999", False), ("https://", False), ("https://host.example/\nsecret", False),
])
def test_only_explicit_safe_https_source_links_can_open(url, expected):
    assert safe_source_url(url) is expected


def test_failed_advice_can_still_export_clickable_real_paper_links(monkeypatch, tmp_path):
    install(monkeypatch, response)
    bundle = retrieve_parameter_sources("Si cutoff", ResearchClient(network_enabled=True))
    path = tmp_path / "research.md"
    result = export_parameter_record("研究Si", bundle, None, path, error="Synthetic truncated reply")
    text = path.read_text(encoding="utf-8")
    assert "](https://doi.org/10.1234/fixture-meta)" in text and "本次没有完成参数建议" in text
    assert "Synthetic truncated reply" in text and result["suggestions"] == 0
    export_parameter_record("研究Si", bundle, None, tmp_path / "research.json")
    assert json.loads((tmp_path / "research.json").read_text(encoding="utf-8"))["advice"] is None


def test_exported_parameters_remain_unapplied_and_cancellation_preserves_existing(monkeypatch, tmp_path):
    install(monkeypatch, response)
    bundle = retrieve_parameter_sources("Si cutoff", ResearchClient(network_enabled=True))
    advice = suggest_qe_parameters(bundle, QESettings(), build_si_bulk(), {"Si": {"element": "Si", "wfc_cutoff_ry": 80.0}})
    path = tmp_path / "record.json"
    export_parameter_record("研究Si", bundle, advice, path)
    original = path.read_bytes()
    document = json.loads(original)
    assert document["advice"]["suggestions"][0]["after"] == 80
    assert document["parameters_applied"] is False and document["scientific_calculations_executed"] is False
    event = threading.Event()
    event.set()
    with pytest.raises(AICancelled):
        export_parameter_record("changed", bundle, None, path, cancel_event=event)
    assert path.read_bytes() == original and not list(tmp_path.glob("*.tmp"))


def test_unrelated_diffraction_results_are_filtered_and_fixed_doi_cannot_be_invented(monkeypatch):
    def handler(request):
        if request.url.host != "api.crossref.org":
            return httpx.Response(200, text=MANUAL)
        if request.url.path.startswith("/works/"):
            return httpx.Response(200, json={"message": {"DOI": "10.9999/wrong", "title": ["Wrong reference"]}})
        return httpx.Response(200, json={"message": {"items": [{"type": "journal-article", "DOI": "10.1234/unrelated",
            "title": ["Diffraction of a plane electromagnetic wave by a dielectric surface"]}]}})
    install(monkeypatch, handler)
    bundle = retrieve_parameter_sources("GaAs surface convergence", ResearchClient(network_enabled=True))
    assert all(source.kind == "official_manual" for source in bundle.evidence)
    assert any("过滤1" in warning for warning in bundle.warnings)
    assert any("DOI" in warning or "10.1038" in warning for warning in bundle.warnings)


def test_trials_supply_numeric_experiments_without_claiming_literature_values():
    settings = QESettings(kpoints=(2, 2, 1))
    original = settings.model_dump()
    plan = convergence_trials(settings, build_si_slab())
    cutoffs = [row for row in plan["rows"] if row["phase"] == "cutoff"]
    meshes = [row["kpoints"] for row in plan["rows"] if row["phase"] == "kpoints"]
    assert [(row["ecutwfc_ry"], row["ecutrho_ry"]) for row in cutoffs] == [(40, 320), (50, 400), (60, 480), (80, 640)]
    assert meshes == [[2, 2, 1], [3, 3, 1], [4, 4, 1]]
    assert plan["origin"] == "local_engineering_rules" and "不是AI预测" in plan["notice"]
    assert plan["parameters_applied"] is False and settings.model_dump() == original


@pytest.mark.parametrize("locked", [["ecutwfc_ry"], ["ecutrho_ry"], ["kpoints"], ["ecutwfc_ry", "ecutrho_ry", "kpoints"]])
def test_trials_keep_locks_and_valid_combined_settings(locked):
    settings = QESettings(kpoints=(2, 2, 1))
    plan = convergence_trials(settings, build_si_slab(), locked_fields=locked)
    for row in plan["rows"]:
        data = settings.model_dump()
        for field in ("ecutwfc_ry", "ecutrho_ry", "kpoints"):
            if field in locked:
                assert row[field] == list(settings.kpoints) if field == "kpoints" else row[field] == getattr(settings, field)
            data[field] = tuple(row[field]) if field == "kpoints" else row[field]
        assert QESettings.model_validate(data)
    if len(locked) == 3:
        assert plan["rows"] == []


def test_trials_use_real_headers_as_starting_values_but_never_cross_schema_limits():
    plan = convergence_trials(QESettings(kpoints=(256, 256, 256), ecutwfc_ry=1800, ecutrho_ry=19000), build_si_bulk(),
        {"Si": {"element": "Si", "wfc_cutoff_ry": 1900.0, "rho_cutoff_ry": 19500.0}})
    assert plan["upf_header_values"][0]["value"] == 1900
    assert all(row["ecutwfc_ry"] <= 2000 and row["ecutrho_ry"] <= 20000 for row in plan["rows"])
    assert all(all(value <= 256 for value in row["kpoints"]) for row in plan["rows"])


def test_trial_export_contains_methods_and_original_current_settings_are_not_changed(monkeypatch, tmp_path):
    install(monkeypatch, response)
    bundle = retrieve_parameter_sources("Si cutoff", ResearchClient(network_enabled=True))
    plan = convergence_trials(QESettings(), build_si_bulk())
    export_parameter_record("研究Si", bundle, None, tmp_path / "record.md", trial_plan=plan)
    text = (tmp_path / "record.md").read_text(encoding="utf-8")
    assert "本地规则生成的收敛试算组合" in text and "| 50.0 | 400.0 |" in text
