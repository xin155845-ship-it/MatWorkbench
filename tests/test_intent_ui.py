"""Native review workflow using explicit protocol fixtures, never model accuracy claims."""
from __future__ import annotations

import os
import threading

import pytest
from test_product_ui import advice_for, project_with_structure, wait_for

pytest_plugins = ["test_product_ui"]
pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")

VAGUE = "帮我弄块砷化镓薄片，横着三排纵着三排"


def interpretation(question=VAGUE, *, purpose="modeling", professional="GaAs表面，3×3", required=False):
    from matwork.ai.intent import IntentInterpretation
    return IntentInterpretation(
        purpose=purpose, original_question=question, professional_question=professional,
        summary="UI协议夹具，仅验证审阅流程，不代表AI理解准确率。",
        term_mappings=[{"original": "薄片", "professional": "表面slab", "explanation": "协议夹具术语对应。"}],
        assumptions=[], unresolved=[], warnings=["协议夹具；没有真实模型或网络调用。"],
        clarification_questions=[{"id": "facet", "question": "需要哪个晶面？",
                                 "options": ["晶面(001)", "晶面(110)"], "required": True}] if required else [],
        research_terms=["Si Quantum ESPRESSO k point convergence"] if purpose == "research" else [],
        needs_confirmation=True, mode="ui_protocol_fixture", model="fixture-model",
    )


@pytest.fixture
def dialogs(product):
    from matwork.ui.workflows import ParameterAdviceDialog, StructureBuilderDialog
    app, window, _ = product
    records = []
    def create(*, research=False, **kwargs):
        dialog = ParameterAdviceDialog(window, **kwargs) if research else StructureBuilderDialog(window, **kwargs)
        if not research:
            dialog.execution_mode.setCurrentIndex(dialog.execution_mode.findData("guided"))
        records.append(dialog)
        dialog.show()
        app.processEvents()
        return dialog
    yield create
    for dialog in records:
        dialog.reject()
        wait_for(app, lambda: not dialog._jobs)


def fixture_interpreter(monkeypatch, *, required=False, professional="GaAs表面，3×3"):
    from matwork.ai import intent
    calls = []
    def interpret(question, **kwargs):
        calls.append((question, kwargs))
        return interpretation(question, purpose=kwargs["purpose"], professional=professional, required=required)
    monkeypatch.setattr(intent, "interpret_intent", interpret)
    return calls


def test_vague_build_reviews_professional_text_then_guidance_then_geometry(product, dialogs, monkeypatch):
    app, window, _ = product
    calls = fixture_interpreter(monkeypatch)
    dialog = dialogs()
    dialog.query.setText(VAGUE)
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    assert len(calls) == 1 and calls[0][1]["purpose"] == "modeling"
    assert dialog.query.text() == VAGUE and dialog.structure is None
    assert not dialog.accept_structure.isEnabled()
    assert dialog.tabs.currentWidget() is dialog._intent_scroll
    dialog.confirm_intent()
    assert dialog._guidance_panel is not None and not dialog._pending
    assert dialog.query.text() == VAGUE
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert len(dialog.structure.sites) == 432 and len(calls) == 1
    assert dialog.accept_structure.isEnabled()
    record = dialog.structure.metadata["intent_interpretation"]
    assert record["original_question"] == VAGUE and record["confirmed_by_user"] is True
    assert record["professional_question"] == "GaAs表面，3×3"
    assert dialog.draft_value("structure", "prompt") == VAGUE


def test_exact_build_preserves_fast_path_and_manual_normalization_is_available(product, dialogs, monkeypatch):
    app, _, _ = product
    calls = fixture_interpreter(monkeypatch)
    dialog = dialogs()
    dialog.query.setText("Si金刚石体相，晶格常数5.43Å，2×2×2超胞")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert not calls and len(dialog.structure.sites) == 64
    original = dialog.structure.id
    dialog.normalize.click()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    assert len(calls) == 1 and dialog.structure.id == original
    assert not dialog.accept_structure.isEnabled()


def test_input_requiring_unit_interpretation_enters_review_before_strict_build(product, dialogs, monkeypatch):
    from matwork.ai import intent
    app, _, _ = product
    calls = []
    def rewrite(question, **kwargs):
        calls.append(question)
        return interpretation(question, professional="GaAs表面，3×3，真空20Å")
    monkeypatch.setattr(intent, "interpret_intent", rewrite)
    dialog = dialogs()
    original = "GaAs表面，3×3，真空2nm"
    dialog.query.setText(original)
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    assert calls == [original] and dialog.query.text() == original
    assert dialog.structure is None and not dialog.error_details.isVisible()


def test_recorded_provider_preview_wording_reaches_missing_parameter_guidance(product, dialogs, monkeypatch):
    app, _, _ = product
    # Wording observed in a real provider response; this test replays a labelled
    # fixture and performs no provider request or scientific calculation.
    professional = "构建GaAs表面，建立3×3超胞，并先预览结构。"
    calls = fixture_interpreter(monkeypatch, professional=professional)
    dialog = dialogs()
    dialog.query.setText(VAGUE)
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    dialog.confirm_intent()
    assert len(calls) == 1 and dialog._guidance_panel is not None
    assert not dialog._pending and dialog.structure is None
    assert dialog._guidance.material == "GaAs" and dialog._guidance.repeat == (3, 3, 1)
    assert dialog.query.text() == VAGUE and not dialog.error_details.isVisible()


def test_required_hints_are_not_silently_defaulted_and_edit_requires_confirmation(product, dialogs, monkeypatch):
    app, _, _ = product
    fixture_interpreter(monkeypatch, required=True)
    dialog = dialogs()
    dialog.query.setText(VAGUE)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    panel = dialog._intent_panel
    assert panel.answers["facet"].currentText() == ""
    dialog.confirm_intent()
    assert dialog.structure is None and not dialog._pending and dialog._confirmed_intent is None
    assert panel.feedback.text() != "专业表述与选项尚未确认。"
    panel.answers["facet"].setCurrentText("晶面(110)")
    panel.professional.setPlainText("GaAs表面，2×2")
    record = panel.resolve()
    assert "晶面(110)" in record["professional_question"] and record["user_edited"] is True
    assert not dialog.accept_structure.isEnabled()


def test_review_edits_and_original_input_changes_invalidate_old_preview(product, dialogs, monkeypatch):
    app, _, _ = product
    fixture_interpreter(monkeypatch)
    dialog = dialogs()
    dialog.query.setText(VAGUE)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    dialog._intent_panel.professional.setPlainText("Si金刚石体相，晶格常数5.43Å，2×2×2超胞")
    dialog.confirm_intent()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    original = dialog.structure.id
    assert dialog.accept_structure.isEnabled()
    dialog._intent_panel.professional.setPlainText("Si金刚石体相，晶格常数5.43Å，1×1×1超胞")
    assert not dialog.accept_structure.isEnabled()
    dialog.rebuild()
    assert not dialog._pending and dialog.structure.id == original
    dialog._intent_panel.professional.setPlainText("Si金刚石体相，晶格常数5.43Å，2×2×2超胞")
    dialog._recipe_changed()
    assert not dialog.accept_structure.isEnabled()
    dialog.accept()
    assert dialog.isVisible()
    dialog.rebuild()
    assert not dialog._pending and dialog.structure.id == original
    dialog.query.setText("换成别的材料")
    assert dialog._intent_panel is None and not dialog.accept_structure.isEnabled()
    assert dialog.structure.id == original


def test_cancelled_interpretation_and_changed_input_discard_late_result(product, dialogs, monkeypatch):
    from matwork.ai import intent
    app, _, _ = product
    dialog = dialogs()
    gate, entered = threading.Event(), threading.Event()
    def delayed(question, **kwargs):
        entered.set()
        gate.wait(5)
        return interpretation(question)
    monkeypatch.setattr(intent, "interpret_intent", delayed)
    dialog.query.setText(VAGUE)
    dialog.interpret()
    wait_for(app, entered.is_set)
    dialog.query.setText("新的原话必须保留")
    assert not dialog._pending
    gate.set()
    wait_for(app, lambda: not dialog._jobs)
    assert dialog._intent_panel is None and dialog.query.text() == "新的原话必须保留"
    assert not dialog.accept_structure.isEnabled()


def test_failed_interpretation_retains_draft_and_existing_preview_then_retry(product, dialogs, monkeypatch):
    from matwork.ai import intent
    app, _, _ = product
    dialog = dialogs()
    dialog.query.setText("Si bulk")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    original = dialog.structure.id
    def fail(*args, **kwargs):
        raise ValueError("协议夹具：服务超时，没有自动转为本地AI结果。")
    monkeypatch.setattr(intent, "interpret_intent", fail)
    dialog.query.setText(VAGUE)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and bool(dialog.error_details.toPlainText()))
    assert dialog.structure.id == original and dialog.query.text() == VAGUE
    assert not dialog.accept_structure.isEnabled() and dialog.normalize.isEnabled()
    fixture_interpreter(monkeypatch)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    assert not dialog.error_details.isVisible() and dialog.structure.id == original


def test_optional_research_review_sends_exact_edited_terms_and_invalidates_stale_advice(product, dialogs, monkeypatch):
    from PySide6.QtCore import Qt

    from matwork.ai import operations, research
    app, window, _ = product
    project_with_structure(product)
    calls = fixture_interpreter(monkeypatch)
    searches = []
    def search(client, query, **kwargs):
        searches.append((query, client.network_enabled))
        return research.ResearchBundle(query=query, evidence=[], warnings=[], sent_to=[], retrieved_at="fixture")
    monkeypatch.setattr(research.ResearchClient, "search", search)
    monkeypatch.setattr(operations, "suggest_qe_parameters", lambda *args, **kwargs: advice_for(window))
    dialog = dialogs(research=True)
    original = "帮我看看这块材料怎么把计算弄稳一点"
    dialog.query.setText(original)
    dialog.network.setChecked(False)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    assert len(calls) == 1 and not searches and dialog.advice is None
    panel = dialog._intent_panel
    panel.terms.setPlainText("Si plane wave cutoff convergence")
    dialog.confirm_intent()
    wait_for(app, lambda: not dialog._pending and dialog.advice is not None)
    assert searches == [("Si plane wave cutoff convergence", False)]
    assert dialog.query.text() == original and "Si plane wave cutoff convergence" in dialog.notes.toPlainText()
    dialog.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    panel.terms.setPlainText("Si k point convergence")
    assert not dialog.apply_button.isEnabled()
    dialog.apply_selected()
    assert dialog.accepted_settings is None and window.qe_ecut.value() == 40


def test_confirmed_research_exclusions_are_visible_locks_and_reach_suggestion_core(product, dialogs, monkeypatch):
    from matwork.ai import intent, operations, research
    app, window, _ = product
    project_with_structure(product)
    original = "帮我查这块硅的k点，别改截断能"
    monkeypatch.setattr(intent, "interpret_intent", lambda question, **kwargs: interpretation(
        question, purpose="research", professional="研究Si的k点采样收敛，保持截断能不变"))
    monkeypatch.setattr(research.ResearchClient, "search", lambda client, query, **kwargs:
                        research.ResearchBundle(query=query, evidence=[], warnings=[], sent_to=[], retrieved_at="fixture"))
    suggestions = []
    def suggest(*args, **kwargs):
        suggestions.append(kwargs)
        return advice_for(window).model_copy(update={"suggestions": []})
    monkeypatch.setattr(operations, "suggest_qe_parameters", suggest)
    dialog = dialogs(research=True)
    dialog.query.setText(original)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    dialog.confirm_intent()
    wait_for(app, lambda: not dialog._pending and dialog.advice is not None)
    assert dialog.locks["ecutwfc_ry"].isChecked() and dialog.locks["ecutrho_ry"].isChecked()
    assert set(suggestions[0]["locked_fields"]) >= {"ecutwfc_ry", "ecutrho_ry"}
    assert original in suggestions[0]["goal"] and "保持截断能不变" in suggestions[0]["goal"]
    assert "锁定" in dialog._intent_panel.feedback.text() and window.qe_ecut.value() == 40


@pytest.mark.parametrize("theme", ["light", "dark", "minimal"])
def test_small_window_review_scrolls_without_overlapping_preview(product, dialogs, monkeypatch, theme):
    from PySide6.QtCore import QPoint, QRect

    from matwork.ui.appearance import AppearanceSettings
    from matwork.ui.style import apply_theme
    app, _, _ = product
    apply_theme(app, AppearanceSettings(theme=theme))
    fixture_interpreter(monkeypatch, required=True)
    dialog = dialogs()
    dialog.resize(760, 530)
    dialog.query.setText(VAGUE)
    dialog.interpret()
    wait_for(app, lambda: not dialog._pending and dialog._intent_panel is not None)
    app.processEvents()
    panel = dialog._intent_panel
    assert panel.professional.width() > 150
    assert dialog._intent_scroll.verticalScrollBar().maximum() > 0
    viewport = QRect(dialog.viewer.viewport.mapTo(dialog, QPoint()), dialog.viewer.viewport.size())
    footer = QRect(dialog.close_button.mapTo(dialog, QPoint()), dialog.close_button.size())
    assert not viewport.intersects(footer)
    assert dialog.normalize.isVisible() and dialog.query.isVisible()
    dialog._intent_scroll.ensureWidgetVisible(panel.confirm_button)
    app.processEvents()
    button = panel.confirm_button.mapTo(dialog._intent_scroll.viewport(), QPoint())
    assert 0 <= button.y() < dialog._intent_scroll.viewport().height()
