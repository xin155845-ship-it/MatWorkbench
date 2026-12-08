"""Real Qt clicks with protocol runtime; never a scientific engine benchmark."""
from __future__ import annotations

import os

import pytest
from test_product_ui import project_with_structure, wait_for
from test_research_workflow import ResearchRuntime

pytest_plugins = ["test_product_ui"]
pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt")


def add_asset(service, tmp_path):
    path = tmp_path / "Si.UPF"
    path.write_text('<UPF><PP_HEADER element="Si" functional="PBE" z_valence="4"/>'
                    '<PP_MESH/><PP_LOCAL/><PP_RHOATOM/></UPF>')
    service.register_asset(str(path), "pseudopotential")


def test_click_one_sentence_runs_plan_and_reopening_recovers_record(product, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.ui.research import ResearchDialog
    app, window, service = product
    project, _ = project_with_structure(product)
    service.runtime = runtime = ResearchRuntime()
    add_asset(service, tmp_path)
    dialog = ResearchDialog(window)
    dialog.show()
    wait_for(app, lambda: not dialog._pending)
    dialog.question.setText("研究Si体相的截断能与k点收敛")
    QTest.mouseClick(dialog.start_button, Qt.MouseButton.LeftButton)
    wait_for(app, lambda: not dialog._pending and dialog.record is not None, timeout=20)
    identity = dialog.record["id"]
    assert dialog.isVisible() and len(runtime.calls) == 1
    assert "最多9次" in dialog.details.toPlainText()
    dialog.reject()
    assert service.get_research(identity)["state"] == "RUNNING"
    for _ in range(15):
        service.tick()
        if service.get_research(identity)["state"] == "SUCCEEDED":
            break
    again = ResearchDialog(window)
    again.show()
    wait_for(app, lambda: not again._pending and again.history.topLevelItemCount() == 1, timeout=20)
    again.history.setCurrentItem(again.history.topLevelItem(0))
    assert "研究记录已更新" in again.status.text()
    assert again.record["id"] == identity and again.report_button.isEnabled()
    assert again.record["state"] == "SUCCEEDED" and len(runtime.calls) == 7
    assert service.list_research(project["id"])[0]["output_directory"]
    again.reject()


def test_blocking_asset_error_stays_visible_without_running_solver(product):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.ui.research import ResearchDialog
    app, window, service = product
    project_with_structure(product)
    dialog = ResearchDialog(window)
    dialog.show()
    wait_for(app, lambda: not dialog._pending)
    QTest.mouseClick(dialog.start_button, Qt.MouseButton.LeftButton)
    wait_for(app, lambda: not dialog._pending and dialog.plan is not None)
    assert dialog.isVisible() and "未启动计算" in dialog.status.text()
    assert "已登记" in dialog.details.toPlainText()
    assert service.list_research() == [] and service.list_runs() == []
    dialog.reject()


def test_changed_input_cannot_reuse_old_preview_and_current_structure_is_explicit(product, tmp_path):
    from matwork.ui.research import ResearchDialog
    app, window, service = product
    _, structure = project_with_structure(product)
    add_asset(service, tmp_path)
    dialog = ResearchDialog(window)
    dialog.show()
    wait_for(app, lambda: not dialog._pending)
    dialog.use_current.setChecked(True)
    dialog.preview()
    wait_for(app, lambda: not dialog._pending and dialog.plan is not None)
    assert dialog.plan["structure"]["id"] == structure.id
    dialog.question.setText("研究GaAs带隙")
    assert dialog.plan is None
    dialog.reject()


def test_multiple_assets_require_a_visible_choice_and_selected_asset_is_used(product, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.ui.research import ResearchDialog

    app, window, service = product
    project_with_structure(product)
    service.runtime = runtime = ResearchRuntime()
    add_asset(service, tmp_path)
    other = tmp_path / "Si-alternative.UPF"
    other.write_text('<UPF><PP_INFO>Alternative synthetic protocol asset</PP_INFO><PP_HEADER element="Si" functional="PBE" z_valence="4"/><PP_MESH/><PP_LOCAL/><PP_RHOATOM/></UPF>')
    selected = service.register_asset(str(other), "pseudopotential")
    dialog = ResearchDialog(window)
    dialog.show()
    wait_for(app, lambda: not dialog._pending)
    QTest.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)
    wait_for(app, lambda: not dialog._pending and dialog.plan is not None)
    assert dialog.asset_box.isVisible() and len(dialog._asset_selectors) == 1
    assert any(c["level"] == "error" for c in dialog.plan["checks"]) and not runtime.calls
    combo = dialog._asset_selectors[0]
    combo.setCurrentIndex(combo.findData(selected["id"]))
    assert dialog.plan is None
    QTest.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)
    wait_for(app, lambda: not dialog._pending and dialog.plan is not None)
    assert not [c for c in dialog.plan["checks"] if c["level"] == "error"]
    assert dialog.plan["qe"]["pseudopotentials"]["Si"] == selected["id"] and not runtime.calls
    QTest.mouseClick(dialog.start_button, Qt.MouseButton.LeftButton)
    wait_for(app, lambda: not dialog._pending and dialog.record is not None, timeout=20)
    assert len(runtime.calls) == 1
    service.cancel_research(dialog.record["id"])
    dialog.reject()
