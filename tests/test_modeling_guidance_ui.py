"""Actual Qt clarification, preview freshness and failure recovery interactions.

No provider or engine requests are made. Run with MATWORK_GUI_TESTS=1 on the
interactive Windows desktop alongside the other native UI acceptance tests.
"""
from __future__ import annotations

import os
import threading
from collections import Counter

import pytest
from test_product_ui import wait_for

pytest_plugins = ["test_product_ui"]
pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")

ORIGINAL = "构建GaAs表面，3*3"
SOURCE = "https://www.ioffe.ru/SVA/NSM/Semicond/GaAs/basic.html"


@pytest.fixture
def modeling_dialogs(product):
    from matwork.ui.workflows import StructureBuilderDialog

    app, window, _ = product
    dialogs = []

    def create(client=None):
        dialog = StructureBuilderDialog(window, client=client)
        dialog.execution_mode.setCurrentIndex(dialog.execution_mode.findData("guided"))
        dialogs.append(dialog)
        dialog.show()
        app.processEvents()
        return dialog

    yield create
    for dialog in dialogs:
        dialog.reject()
        wait_for(app, lambda: not dialog._jobs)


def _guide(dialog):
    dialog.query.setText(ORIGINAL)
    dialog.propose()
    assert dialog._guidance_panel is not None
    assert not dialog._pending and not dialog._jobs
    return dialog._guidance_panel


def _guided_preview(app, dialog):
    panel = _guide(dialog)
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    return panel, dialog.structure


def _vacuum_gap(structure):
    heights = [site.position[2] for site in structure.sites]
    return structure.cell[2][2] - (max(heights) - min(heights))


def test_incomplete_gaas_request_shows_local_fields_before_any_ai_job(product, modeling_dialogs):
    from PySide6.QtWidgets import QLabel

    from matwork.ai.connections import profile_from_preset

    class MustNotCallProvider:
        profile = profile_from_preset("deepseek", name="UI protocol fixture", model="fixture-model",
                                      base_url="https://fixture.invalid")

        def __init__(self):
            self.calls = []

        def generate_json(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            raise AssertionError("Incomplete requests must not spend a provider call")

    client = MustNotCallProvider()
    dialog = modeling_dialogs(client)
    panel = _guide(dialog)
    assert client.calls == []
    assert dialog.structure is None and not dialog.accept_structure.isEnabled()
    assert set(panel.fields) == {"a_angstrom", "miller", "layers", "vacuum_gap_angstrom"}
    assert panel.fields["a_angstrom"].value() == pytest.approx(5.65325)
    assert panel.fields["miller"].text() == "0,0,1"
    assert panel.fields["layers"].value() == 6
    assert panel.fields["vacuum_gap_angstrom"].value() == 20
    labels = "\n".join(label.text() for label in panel.findChildren(QLabel))
    assert SOURCE in labels and "300K" in labels and "软件初值" in labels
    assert "闪锌矿" in labels and "3×3×1" in labels
    assert dialog.query.text() == ORIGINAL
    assert dialog.generate.text() == "确认参数并生成"
    assert dialog.tabs.currentWidget() is dialog._guidance_scroll


def test_confirmed_gaas_request_builds_actual_geometry_and_keeps_parameter_provenance(product, modeling_dialogs):
    app, window, _ = product
    dialog = modeling_dialogs()
    panel, structure = _guided_preview(app, dialog)
    assert len(structure.sites) == 432
    assert Counter(site.symbol for site in structure.sites) == {"Ga": 216, "As": 216}
    assert structure.pbc == (True, True, False)
    assert _vacuum_gap(structure) == pytest.approx(20)
    assert dialog.viewer.structure.id == structure.id
    assert structure.metadata["optimized"] is False
    assert structure.metadata["recipe_provenance"]["mode"] == "deterministic_rule"
    provenance = structure.metadata["modeling_guidance"]
    assert provenance["original_question"] == ORIGINAL
    assert provenance["confirmed_parameters"] == panel.values()
    assert "3×3×1" in provenance["resolved_question"]
    reference = next(item for item in provenance["parameter_sources"] if item["field"] == "a_angstrom")
    assert reference["url"] == SOURCE and "300K" in reference["origin"]
    assert reference["value"] == pytest.approx(5.65325)
    assert dialog.query.text() == ORIGINAL and dialog.draft_value("structure", "prompt") == ORIGINAL
    assert dialog.accept_structure.isEnabled()
    assert dialog.tabs.currentWidget() is dialog.notes


def test_assisted_choices_apply_only_selected_values_before_generating(product, modeling_dialogs):
    app, _, _ = product
    dialog = modeling_dialogs()
    panel = _guide(dialog)
    panel.presets["miller"].setCurrentText("1,1,0")
    panel.presets["layers"].setCurrentIndex(panel.presets["layers"].findData(4))
    panel.presets["vacuum_gap_angstrom"].setCurrentIndex(panel.presets["vacuum_gap_angstrom"].findData(25))
    assert not dialog._pending and dialog.structure is None
    assert panel.fields["a_angstrom"].value() == pytest.approx(5.65325)
    assert panel.values()["miller"] == [1, 1, 0]
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert len(dialog.structure.sites) == 288
    assert dialog._proposal.plan.operations[0].miller == [1, 1, 0]
    assert dialog._proposal.plan.operations[0].layers == 4
    assert _vacuum_gap(dialog.structure) == pytest.approx(25)
    assert dialog.accept_structure.isEnabled()


def test_changed_confirmed_parameters_and_prompt_cannot_accept_or_rebuild_stale_preview(product, modeling_dialogs):
    app, _, _ = product
    dialog = modeling_dialogs()
    panel, original = _guided_preview(app, dialog)
    panel.fields["vacuum_gap_angstrom"].setValue(25)
    assert not dialog.accept_structure.isEnabled()
    dialog.rebuild()
    assert not dialog._pending and not dialog._jobs
    assert dialog.structure.id == original.id and not dialog.accept_structure.isEnabled()
    assert "重新解析" in dialog.status.text()
    panel.fields["vacuum_gap_angstrom"].setValue(20)
    assert dialog.accept_structure.isEnabled()
    dialog.query.setText("构建GaAs表面，2*2")
    assert dialog._guidance_panel is None
    assert not dialog.accept_structure.isEnabled()
    dialog.rebuild()
    assert not dialog._pending and dialog.structure.id == original.id
    dialog.propose()
    assert dialog._guidance.repeat == (2, 2, 1)
    assert not dialog.accept_structure.isEnabled() and not dialog._jobs


def test_complete_explicit_parameters_generate_with_one_click_and_are_preserved(product, modeling_dialogs):
    app, _, _ = product
    dialog = modeling_dialogs()
    original = "搭建GaAs(001)的表面结构，a=5.7Å，4个等价层，真空25Å，2*1"
    dialog.query.setText(original)
    dialog.propose()
    assert dialog._guidance_panel is None
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert len(dialog.structure.sites) == 64
    assert dialog._proposal.plan.recipe.a_angstrom == 5.7
    assert dialog._proposal.plan.operations[0].layers == 4
    assert dialog._proposal.plan.operations[-1].repeat == [2, 1, 1]
    assert _vacuum_gap(dialog.structure) == pytest.approx(25)
    assert dialog.accept_structure.isEnabled() and dialog.query.text() == original


def test_long_error_is_scrollable_and_does_not_cover_or_collapse_viewport(product, modeling_dialogs):
    from PySide6.QtCore import QPoint, QRect

    app, _, _ = product
    dialog = modeling_dialogs()
    dialog.resize(940, 730)
    _guide(dialog)
    detail = "模型请求失败；下列是协议测试详情，无真实网络请求。\n" + "参数校验详情仍需完整显示和滚动查看。\n" * 200
    dialog.show_error("请求未完成；输入和已有结果已保留，可重试。", detail)
    # Native-child resize/layout events are posted in stages on Windows. Wait
    # for settled geometry before inspecting overlap, as the screen check does.
    wait_for(app, lambda: dialog.viewer.viewport.mapTo(dialog, QPoint(0, 0)).y() +
             dialog.viewer.viewport.height() < dialog.error_details.y(), timeout=3)
    assert dialog.error_details.isVisible()
    assert dialog.error_details.toPlainText() == detail
    assert dialog.error_details.height() <= 100
    assert dialog.error_details.verticalScrollBar().maximum() > 0
    assert dialog.status.height() <= 58
    assert dialog.viewer.viewport.height() >= 140
    viewport = QRect(dialog.viewer.viewport.mapTo(dialog, QPoint(0, 0)), dialog.viewer.viewport.size())
    error = QRect(dialog.error_details.mapTo(dialog, QPoint(0, 0)), dialog.error_details.size())
    assert not viewport.intersects(error)
    assert viewport.bottom() < error.top()
    assert dialog.viewer.viewport.currentWidget() is dialog.viewer.empty_state
    assert dialog.query.text() == ORIGINAL


def test_failed_regeneration_retains_input_confirmed_fields_and_preview_then_retries(product, modeling_dialogs, monkeypatch):
    from matwork.ai import modeling

    app, _, _ = product
    dialog = modeling_dialogs()
    panel, original = _guided_preview(app, dialog)
    panel.fields["vacuum_gap_angstrom"].setValue(25)
    actual = modeling.propose_modeling

    def fail(*args, **kwargs):
        raise ValueError("测试用协议失败，不代表真实AI结果。" * 80)

    monkeypatch.setattr(modeling, "propose_modeling", fail)
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and bool(dialog.error_details.toPlainText()))
    assert dialog.structure.id == original.id and dialog.viewer.structure.id == original.id
    assert dialog.query.text() == ORIGINAL
    assert panel.fields["vacuum_gap_angstrom"].value() == 25
    assert not dialog.accept_structure.isEnabled()
    assert dialog.query.isEnabled() and panel.isEnabled()
    assert "测试用协议失败" in dialog.error_details.toPlainText()
    monkeypatch.setattr(modeling, "propose_modeling", actual)
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure.id != original.id)
    assert _vacuum_gap(dialog.structure) == pytest.approx(25)
    assert dialog.accept_structure.isEnabled()
    assert not dialog.error_details.isVisible()


def test_cancelled_regeneration_discards_late_result_and_keeps_dirty_fields(product, modeling_dialogs, monkeypatch):
    from matwork.ai import modeling

    app, _, _ = product
    dialog = modeling_dialogs()
    panel, original = _guided_preview(app, dialog)
    panel.fields["vacuum_gap_angstrom"].setValue(25)
    entered, gate = threading.Event(), threading.Event()
    actual = modeling.propose_modeling

    def delayed(*args, **kwargs):
        entered.set()
        gate.wait(5)
        return actual(*args, **kwargs)

    monkeypatch.setattr(modeling, "propose_modeling", delayed)
    try:
        dialog.propose()
        wait_for(app, entered.is_set)
        assert not panel.isEnabled()
        dialog.cancel_pending()
        assert not dialog._pending
        assert dialog.query.text() == ORIGINAL and panel.fields["vacuum_gap_angstrom"].value() == 25
        assert panel.isEnabled() and dialog.query.isEnabled()
        assert dialog.structure.id == original.id and not dialog.accept_structure.isEnabled()
    finally:
        gate.set()
        wait_for(app, lambda: not dialog._jobs)
    assert dialog.structure.id == original.id and _vacuum_gap(dialog.structure) == pytest.approx(20)
    assert not dialog.accept_structure.isEnabled()
    assert "停止等待" in dialog.status.text()


@pytest.mark.parametrize("theme", ["light", "dark", "minimal"])
def test_guidance_numeric_values_remain_readable_at_small_window(product, modeling_dialogs, tmp_path, theme):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QStyle, QStyleOptionFrame

    from matwork.ui.appearance import AppearanceSettings
    from matwork.ui.style import apply_theme

    app, _, _ = product
    apply_theme(app, AppearanceSettings(theme=theme))
    dialog = modeling_dialogs()
    # QA only: capture our actual native dialog without another desktop window
    # obscuring the values. Product windows retain their normal stacking order.
    dialog.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    dialog.resize(940, 730)
    panel = _guide(dialog)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    QTest.qWait(180)
    point = dialog.mapToGlobal(QPoint(0, 0))
    screenshot = dialog.screen().grabWindow(0, point.x(), point.y(), dialog.width(), dialog.height())
    assert not screenshot.isNull()
    assert screenshot.save(str(tmp_path / f"numeric-guidance-{theme}.png"))
    for name, expected in (("a_angstrom", "5.65325"), ("layers", "6"), ("vacuum_gap_angstrom", "20.00")):
        field = panel.fields[name]
        editor = field.lineEdit()
        option = QStyleOptionFrame()
        editor.initStyleOption(option)
        content = editor.style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, editor)
        assert editor.text() == expected
        assert content.width() >= editor.fontMetrics().horizontalAdvance(expected) + 4, (
            theme, name, editor.geometry(), content, expected)
        assert content.height() >= editor.fontMetrics().height(), (theme, name, content)
    assert panel.values()["a_angstrom"] == pytest.approx(5.65325)
    assert panel.values()["layers"] == 6
    assert panel.values()["vacuum_gap_angstrom"] == 20
