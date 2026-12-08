"""Native 0.3.6 builder regressions; all model/research responses are fixtures."""
from __future__ import annotations

import json
import os
import threading
from types import SimpleNamespace

import pytest
from test_intent_ui import fixture_interpreter
from test_product_ui import project_with_structure, wait_for
from test_research_modeling_ui import GOAL, fixture_research

pytest_plugins = ["test_product_ui"]
pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")


@pytest.fixture
def dialogs(product):
    from matwork.ui.workflows import StructureBuilderDialog
    app, window, _ = product
    records = []
    def create(**kwargs):
        dialog = StructureBuilderDialog(window, **kwargs)
        records.append(dialog)
        dialog.research_network.setChecked(False)
        dialog.show()
        app.processEvents()
        return dialog
    yield create
    for dialog in records:
        dialog.reject()
        wait_for(app, lambda: not dialog._jobs)


def fixture_client(provider="deepseek"):
    from matwork.ai.connections import AIClient, profile_from_preset
    # No credentials, network permission, or project-data permission.
    return AIClient(profile_from_preset(provider, model="fixture-model").model_copy(update={
        "max_output_tokens": 4096, "timeout_seconds": 90, "allowed_scopes": ["question"]}))


@pytest.mark.parametrize(("question", "atoms"), [
    ("Si金刚石体相，晶格常数5.43Å，2×2×2超胞", 64),
    ("Ge金刚石体相，晶格常数5.66Å，2×2×1超胞", 32),
    ("GaAs闪锌矿体相，晶格常数5.65Å", 8),
])
def test_automatic_exact_build_works_with_cloud_selected_but_unavailable(product, dialogs, monkeypatch, question, atoms):
    from matwork.ai.connections import AIClient
    app, _, _ = product
    client = fixture_client()
    original = client.profile.model_dump()
    monkeypatch.setattr(AIClient, "generate_json", lambda *a, **k: pytest.fail("Exact automatic commands must stay local"))
    dialog = dialogs(client=client)
    dialog.query.setText(question)
    dialog.generate.click()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert len(dialog.structure.sites) == atoms
    assert dialog._proposal.mode == "deterministic_rule"
    assert "由本地科研规则解析" in dialog.auto_notes.toPlainText()
    assert dialog.accept_structure.isEnabled()
    assert client.profile.model_dump() == original


def test_explicit_ai_mode_calls_selected_model_with_session_budget(product, dialogs, monkeypatch):
    from matwork.ai.connections import AIClient
    app, _, _ = product
    calls = []
    def generate(client, task, payload, schema, **kwargs):
        calls.append((client.profile.model_dump(), task, kwargs))
        return SimpleNamespace(value=schema.model_validate({"plan": payload["recognized_plan"],
            "assumptions": [], "refusal": None}), provider="ui_protocol_fixture", model="fixture-model")
    monkeypatch.setattr(AIClient, "generate_json", generate)
    client = fixture_client()
    original = client.profile.model_dump()
    dialog = dialogs(client=client)
    dialog.execution_mode.setCurrentIndex(dialog.execution_mode.findData("ai"))
    dialog.query.setText("Si bulk 2x2x1")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert len(calls) == 1 and calls[0][1] == "structure_plan"
    assert calls[0][0]["max_output_tokens"] == 16384 and calls[0][0]["timeout_seconds"] == 240
    assert calls[0][0]["external_network_enabled"] is False
    assert calls[0][0]["allowed_scopes"] == ["question"]
    assert client.profile.model_dump() == original
    assert "当前AI解析" in dialog.notes.toPlainText()


@pytest.mark.parametrize(("provider", "enabled", "tokens", "timeout"), [
    ("deepseek", True, 16384, 240), ("deepseek", False, 4096, 90), ("openai", False, 4096, 90),
])
def test_interpretation_uses_same_session_budget_without_expanding_permissions(product, dialogs, monkeypatch,
                                                                            provider, enabled, tokens, timeout):
    app, _, _ = product
    calls = fixture_interpreter(monkeypatch, professional="Si bulk")
    client = fixture_client(provider)
    original = client.profile.model_dump()
    dialog = dialogs(client=client)
    assert dialog.research_extended_budget.isChecked() is (provider == "deepseek")
    dialog.research_extended_budget.setChecked(enabled)
    dialog.query.setText("帮我弄一块硅")
    dialog.normalize.click()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    profile = calls[0][1]["client"].profile
    assert (profile.max_output_tokens, profile.timeout_seconds) == (tokens, timeout)
    assert profile.allowed_scopes == ["question"] and profile.external_network_enabled is False
    assert client.profile.model_dump() == original
    assert not dialog.research_ai_scope.isChecked()


def test_confirmed_purpose_routes_to_research_and_preserves_original_on_retry(product, dialogs, monkeypatch):
    app, window, _ = product
    raw = "帮我弄一片砷化镓，看看长膜时小岛怎么冒出来"
    professional = "请调研资料，" + GOAL
    fixture_interpreter(monkeypatch, professional=professional)
    calls = fixture_research(monkeypatch)
    dialog = dialogs()
    dialog.research_network.setChecked(True)
    dialog.query.setText(raw)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    dialog.confirm_intent()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert len(calls) == 1 and calls[0][0] == professional
    assert dialog.query.text() == raw and dialog.draft_value("structure", "prompt") == raw
    assert dialog.structure.metadata["intent_interpretation"]["original_question"] == raw
    assert dialog.generate.text() == "调研并搭建"
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and len(calls) == 2)
    assert calls[1][0] == professional
    assert dialog.structure.metadata["intent_interpretation"]["original_question"] == raw


def test_current_structure_purpose_never_silently_builds_a_new_research_base(product, dialogs, monkeypatch):
    from matwork.ai import research_modeling
    app, _, _ = product
    _, original = project_with_structure(product)
    fixture_interpreter(monkeypatch, professional="当前结构，将第1个原子替换为P")
    monkeypatch.setattr(research_modeling, "research_modeling",
                        lambda *a, **k: pytest.fail("Current edits must never enter new-base research"))
    dialog = dialogs()
    dialog.execution_mode.setCurrentIndex(dialog.execution_mode.findData("guided"))
    dialog.source_mode.setCurrentIndex(dialog.source_mode.findData("current"))
    dialog.query.setText("把当前晶体第1个原子换成磷，用于研究掺杂")
    assert dialog.generate.text() == "一键生成并预览"
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    dialog.confirm_intent()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert dialog.structure.parent_id == original.id and dialog.structure.sites[0].symbol == "P"
    assert len(dialog.structure.sites) == len(original.sites)
    dialog.research_build()
    assert not dialog._pending and "当前操作对象" in dialog.status.text()


@pytest.mark.parametrize("change", ["query", "source", "execution"])
def test_old_research_plan_cannot_be_rebuilt_or_exported_as_changed_request(product, dialogs, monkeypatch, change):
    from PySide6.QtWidgets import QFileDialog
    app, _, _ = product
    project_with_structure(product)
    fixture_research(monkeypatch)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *a, **k: pytest.fail("Stale preview must not offer export"))
    dialog = dialogs()
    dialog.query.setText(GOAL)
    dialog.research_network.setChecked(True)
    dialog.research_build()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    old_id = dialog.structure.id
    if change == "query":
        dialog.query.setText("Si bulk")
    elif change == "source":
        dialog.source_mode.setCurrentIndex(dialog.source_mode.findData("current"))
    else:
        dialog.execution_mode.setCurrentIndex(dialog.execution_mode.findData("ai"))
    assert dialog.structure.id == old_id
    assert not dialog.update_preview.isEnabled() and not dialog.accept_structure.isEnabled()
    assert not dialog.export_research_button.isEnabled()
    dialog.rebuild()
    dialog.export_research()
    dialog.accept()
    assert not dialog._pending and dialog.isVisible()
    assert dialog.structure.id == old_id and not dialog.accept_structure.isEnabled()


def test_advanced_plan_can_rebuild_only_for_same_request(product, dialogs):
    app, _, _ = product
    dialog = dialogs()
    dialog.query.setText("Si bulk")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    previous_mesh = dialog.structure.metadata["auto_build"]["parameter_recommendations"][0]["value"]
    plan = json.loads(dialog.recipe.toPlainText())
    plan["repeat"] = [2, 1, 1]
    dialog.recipe.setPlainText(json.dumps(plan))
    assert dialog.update_preview.isEnabled() and not dialog.accept_structure.isEnabled()
    dialog.rebuild()
    wait_for(app, lambda: not dialog._pending and len(dialog.structure.sites) == 16)
    assert dialog.accept_structure.isEnabled()
    record = dialog.structure.metadata["auto_build"]
    assert record["mode"] == "manual_theory"
    assert record["parameter_recommendations"][0]["value"][0] < previous_mesh[0]
    assert "重新估算" in dialog.auto_notes.toPlainText() and "重新核对原结构选择" in dialog.auto_notes.toPlainText()
    dialog.query.setText("GaAs表面")
    assert not dialog.update_preview.isEnabled()
    dialog.rebuild()
    assert not dialog._pending and len(dialog.structure.sites) == 16


def test_vague_and_purpose_inputs_preview_candidates_and_parameters_without_research(product, dialogs, monkeypatch):
    from matwork.ai import intent, research_modeling
    app, _, _ = product
    monkeypatch.setattr(intent, "interpret_intent", lambda *a, **k: pytest.fail("Automatic mode must not require intent confirmation"))
    monkeypatch.setattr(research_modeling, "research_modeling", lambda *a, **k: pytest.fail("Purpose alone must not trigger research"))
    dialog = dialogs()
    for question, elements in [
        ("随便做个结构", {"Si"}),
        ("弄块砷化镓薄片3×3", {"Ga", "As"}),
        ("GaN蓝光外延先做个底", {"Ga", "N"}),
        (GOAL, {"Ga", "As"}),
    ]:
        dialog.query.setText(question)
        dialog.research_network.setChecked(True)
        assert dialog.generate.text() == "一键搭建并推荐"
        dialog.generate.click()
        wait_for(app, lambda: not dialog._pending and dialog.accept_structure.isEnabled())
        assert {site.symbol for site in dialog.structure.sites} == elements
        assert dialog._guidance_panel is None and dialog._intent_panel is None and dialog._research_panel is None
        assert dialog.query.text() == question and dialog.tabs.currentWidget() is dialog.auto_notes
        record = dialog.structure.metadata["auto_build"]
        assert record["original_question"] == question and record["research_performed"] is False
        assert record["scientific_calculations_executed"] is False
        assert len(record["parameter_recommendations"]) >= 5
        assert "尚未收敛验证" in dialog.auto_notes.placeholderText()
        assert "k点网格" in dialog.auto_notes.toPlainText()
        if question == GOAL:
            assert any("成核" in item for item in record["unmet_requirements"])


def test_automatic_ai_failure_is_visible_but_retains_theoretical_candidate(product, dialogs, monkeypatch):
    from matwork.ai.connections import AIClient
    from matwork.ai.provider import AIProviderError
    app, _, _ = product
    def unavailable(*args, **kwargs):
        raise AIProviderError("协议夹具：服务不可用")
    monkeypatch.setattr(AIClient, "generate_json", unavailable)
    dialog = dialogs(client=fixture_client())
    dialog.query.setText("随便做个结构")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert dialog._auto_result.ai_error and dialog._auto_result.mode == "local_theory"
    assert "AI不可用" in dialog.status.text() and "协议夹具：服务不可用" in dialog.auto_notes.toPlainText()
    assert dialog.accept_structure.isEnabled() and dialog.query.text() == "随便做个结构"


def test_automatic_unresolved_current_edit_keeps_geometry_and_disables_plan_rebuild(product, dialogs):
    app, _, _ = product
    _, original = project_with_structure(product)
    dialog = dialogs()
    dialog.source_mode.setCurrentIndex(dialog.source_mode.findData("current"))
    dialog.query.setText("给这个晶体加一个晶体管")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert dialog.structure.id != original.id and dialog.structure.parent_id == original.id
    assert dialog.structure.cell == original.cell
    assert [s.model_dump() for s in dialog.structure.sites] == [s.model_dump() for s in original.sites]
    assert dialog._proposal is None and dialog.recipe.isReadOnly() and not dialog.recipe.toPlainText()
    assert dialog.accept_structure.isEnabled() and not dialog.update_preview.isEnabled()
    assert "所需编辑尚未执行" in dialog.status.text() and "尚未满足的要求" in dialog.auto_notes.toPlainText()
    dialog.rebuild()
    assert not dialog._pending


def test_automatic_cancel_and_new_input_discard_late_candidate(product, dialogs, monkeypatch):
    from matwork.ai import build_assistant
    app, _, _ = product
    actual = build_assistant.auto_build
    entered, gate = threading.Event(), threading.Event()
    def delayed(question, **kwargs):
        entered.set()
        gate.wait(5)
        return actual(question, **kwargs)
    monkeypatch.setattr(build_assistant, "auto_build", delayed)
    dialog = dialogs()
    dialog.query.setText("随便做个结构")
    try:
        dialog.propose()
        wait_for(app, entered.is_set)
        dialog.query.setText("GaN薄片")
        assert not dialog._pending and dialog.generate.isEnabled()
    finally:
        gate.set()
        wait_for(app, lambda: not dialog._jobs)
    assert dialog.structure is None and dialog.query.text() == "GaN薄片"
    assert not dialog.accept_structure.isEnabled()


def test_invalid_ai_connection_still_opens_builder_and_saves_theoretical_candidate(product, monkeypatch):
    from test_product_ui import automate_modal

    from matwork.ui import workflows
    app, window, service = product
    project, original = project_with_structure(product)
    def invalid(*args, **kwargs):
        raise ValueError("协议夹具：尚未选择模型")
    monkeypatch.setattr(workflows, "active_client", invalid)
    def start(dialog):
        assert dialog.client is None
        assert "AI连接尚未就绪" in dialog.status.text()
        dialog.query.setText("随便做个结构")
        dialog.propose()
    def finish(dialog):
        assert dialog.structure.metadata["auto_build"]["mode"] == "local_theory"
        dialog.accept()
    automate_modal(monkeypatch, app, workflows.StructureBuilderDialog, window.build_with_ai, start,
                   lambda dialog: not dialog._pending and dialog.structure is not None, finish)
    wait_for(app, lambda: not window._tasks and window._structure.id != original.id)
    assert len(service.list_structures(project["id"])) == 2 and not service.list_runs(project["id"])


def test_research_needs_input_keeps_evidence_as_reference_and_previews_theory(product, dialogs, monkeypatch):
    app, _, _ = product
    fixture_research(monkeypatch, needs_input=True)
    dialog = dialogs()
    dialog.query.setText(GOAL)
    dialog.research_network.setChecked(True)
    dialog.research_build()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert dialog._research_dossier is None and dialog._research_reference_dossier.status == "needs_input"
    assert dialog._research_panel is not None and dialog.accept_structure.isEnabled()
    assert not dialog.export_research_button.isEnabled()
    record = dialog.structure.metadata["auto_build"]
    assert record["research_attempt_status"] == "needs_input"
    assert record["source_summary"][0]["source_id"] == "ui_fixture"
    assert all("https://example.org/fixture" not in item["source_urls"] for item in record["parameter_recommendations"])
    assert "调研尚未完成" in dialog.auto_notes.toPlainText()
    assert "本次未联网调研" not in dialog.auto_notes.toPlainText()
    assert "独立理论候选" in dialog._research_panel.scope.text()


def test_failed_research_uses_no_ai_for_theory_and_records_failure(product, dialogs, monkeypatch):
    from matwork.ai import build_assistant, research_modeling
    from matwork.ai.connections import AIClient
    from matwork.ai.provider import AIProviderError
    app, _, _ = product
    client = fixture_client()
    client.profile = client.profile.model_copy(update={"external_network_enabled": True,
        "allowed_scopes": ["question", "research_metadata"]})
    original = client.profile.model_dump()
    calls = []
    def fail(*args, **kwargs):
        calls.append(kwargs["client"])
        raise AIProviderError("协议夹具：调研模型服务超时")
    monkeypatch.setattr(research_modeling, "research_modeling", fail)
    monkeypatch.setattr(AIClient, "generate_json", lambda *a, **k: pytest.fail("Theoretical fallback must not call AI"))
    actual = build_assistant.auto_build
    theory_clients = []
    def theory(question, **kwargs):
        theory_clients.append(kwargs["client"])
        return actual(question, **kwargs)
    monkeypatch.setattr(build_assistant, "auto_build", theory)
    dialog = dialogs(client=client)
    dialog.query.setText(GOAL)
    dialog.research_network.setChecked(True)
    dialog.research_build()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert len(calls) == 1 and theory_clients == [None]
    assert dialog.accept_structure.isEnabled() and not dialog.export_research_button.isEnabled()
    record = dialog.structure.metadata["auto_build"]
    assert record["research_attempt_status"] == "failed" and record["source_summary"] == []
    assert "调研模型服务超时" in record["research_failure_reason"]
    assert "调研尚未完成" in dialog.status.text() and "调研模型服务超时" in dialog.auto_notes.toPlainText()
    assert client.profile.model_dump() == original


@pytest.mark.parametrize("reason", ["offline", "not_authorized"])
def test_research_without_permission_previews_theory_without_sending_anything(product, dialogs, monkeypatch, reason):
    from matwork.ai import research_modeling
    from matwork.ai.connections import AIClient
    app, _, _ = product
    monkeypatch.setattr(research_modeling, "research_modeling",
                        lambda *a, **k: pytest.fail("Unapproved research must not send requests"))
    monkeypatch.setattr(AIClient, "generate_json", lambda *a, **k: pytest.fail("Permission fallback must remain local"))
    client = fixture_client() if reason == "not_authorized" else None
    dialog = dialogs(client=client)
    dialog.query.setText(GOAL)
    dialog.research_network.setChecked(reason != "offline")
    dialog.research_build()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert dialog.structure.metadata["auto_build"]["research_attempt_status"] == reason
    assert dialog.accept_structure.isEnabled() and not dialog.export_research_button.isEnabled()
    if client:
        assert not client.profile.external_network_enabled and client.profile.allowed_scopes == ["question"]
        assert not dialog.research_ai_scope.isChecked()


def test_confirmed_original_intent_survives_switching_from_auto_to_guided(product, dialogs, monkeypatch):
    app, _, _ = product
    raw = "帮我搭块硅"
    fixture_interpreter(monkeypatch, professional="Si bulk")
    dialog = dialogs()
    dialog.query.setText(raw)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    dialog.confirm_intent()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    previous = dialog.structure.id
    dialog.execution_mode.setCurrentIndex(dialog.execution_mode.findData("guided"))
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure.id != previous)
    assert dialog.structure.metadata["intent_interpretation"]["original_question"] == raw
    assert dialog.structure.metadata["intent_interpretation"]["professional_question"] == "Si bulk"


def test_actual_structure_summary_shows_gan_lattice_and_updates_after_manual_repeat(product, dialogs):
    app, _, _ = product
    dialog = dialogs()
    dialog.query.setText("GaN体相")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    text = dialog.auto_notes.toPlainText()
    assert "当前实际结构" in text and "c=5.185" in text and "u=" in text
    assert text.index("当前实际结构") < text.index("理论试算参数")
    assert f"原子数：{len(dialog.structure.sites)}" in text
    assert "周期边界：a=周期，b=周期，c=周期" in text
    previous_atoms = len(dialog.structure.sites)
    recipe = json.loads(dialog.recipe.toPlainText())
    if "source" in recipe:
        recipe["operations"].append({"op": "supercell", "repeat": [2, 1, 1]})
    else:
        recipe["repeat"][0] *= 2
    dialog.recipe.setPlainText(json.dumps(recipe))
    dialog.rebuild()
    wait_for(app, lambda: not dialog._pending and len(dialog.structure.sites) == previous_atoms * 2)
    text = dialog.auto_notes.toPlainText()
    assert f"原子数：{len(dialog.structure.sites)}" in text and "c=5.185" in text and "u=" in text
    length = sum(value ** 2 for value in dialog.structure.cell[0]) ** .5
    assert f"a={length:.6g}Å" in text
    assert dialog.structure.metadata["auto_build"]["mode"] == "manual_theory"
