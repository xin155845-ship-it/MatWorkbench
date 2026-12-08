"""Exercise real structure-tool previews and immutable save/undo on native Qt."""
from __future__ import annotations

import json
import os

import pytest
from test_product_ui import automate_modal, project_with_structure, wait_for

pytest_plugins = ["test_product_ui"]
pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")


def test_manual_substitution_preview_save_undo_redo(product, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.ui.modeling import ModelingDialog

    app, window, service = product
    project, original = project_with_structure(product)
    window.viewer.select_ids([original.sites[0].atom_id])

    def start(dialog):
        dialog.operation.setCurrentIndex(dialog.operation.findData("substitute"))
        assert dialog.selected_indices == [1]
        dialog.target_element.setText("P")
        QTest.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)

    def finish(dialog):
        assert dialog.structure.sites[0].symbol == "P"
        assert dialog.structure.sites[0].atom_id == original.sites[0].atom_id
        assert dialog.structure.parent_id == original.id
        assert len(service.list_structures(project["id"])) == 1
        QTest.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)

    automate_modal(monkeypatch, app, ModelingDialog, window.open_modeling_tools, start,
                   lambda d: not d._pending and d.structure is not None, finish)
    wait_for(app, lambda: not window._tasks and window._structure.id != original.id)
    saved_id = window._structure.id
    assert len(service.list_structures(project["id"])) == 2
    window.undo()
    assert window._structure.id == original.id
    window.redo()
    assert window._structure.id == saved_id
    assert service.get_structure(original.id).sites[0].symbol == "Si"
    assert not service.list_runs(project["id"])


def test_manual_dirty_form_cannot_save_old_preview(product):
    from matwork.ui.modeling import ModelingDialog

    app, window, _ = product
    project_with_structure(product)
    dialog = ModelingDialog(window, "supercell")
    dialog.show()
    dialog.preview()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert len(dialog.structure.sites) == 32
    assert dialog.apply_button.isEnabled()
    dialog.repeat[0].setValue(3)
    assert not dialog.apply_button.isEnabled()
    assert len(dialog.structure.sites) == 32
    dialog.preview()
    wait_for(app, lambda: not dialog._pending and len(dialog.structure.sites) == 48)
    assert dialog.apply_button.isEnabled()
    dialog.reject()


def test_manual_new_material_requires_explicit_lattice(product):
    from matwork.ui.modeling import ModelingDialog

    app, window, _ = product
    project_with_structure(product)
    dialog = ModelingDialog(window)
    dialog.show()
    dialog.material.setCurrentIndex(dialog.material.findData("Ge"))
    dialog.preview()
    assert not dialog._pending
    assert dialog.structure is None
    assert not dialog.apply_button.isEnabled()
    dialog.lattice_a.setValue(5.66)
    dialog.preview()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    assert {s.symbol for s in dialog.structure.sites} == {"Ge"}
    assert dialog.structure.parent_id is None
    dialog.reject()


def test_ai_surface_chain_preview_then_save(product, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.ui.workflows import StructureBuilderDialog

    app, window, service = product
    project, original = project_with_structure(product)

    def start(dialog):
        dialog.query.setText("构建Si(111)表面，晶格常数5.43Å，6个晶面层，真空20Å，固定底部2层")
        QTest.mouseClick(dialog.generate, Qt.MouseButton.LeftButton)

    def finish(dialog):
        assert len(dialog.structure.sites) == 48
        assert dialog.structure.pbc == (True, True, False)
        assert 0 < sum(all(s.fixed) for s in dialog.structure.sites) < 48
        plan = json.loads(dialog.recipe.toPlainText())
        assert [op["op"] for op in plan["operations"]] == ["cleave", "fix"]
        assert len(service.list_structures(project["id"])) == 1
        QTest.mouseClick(dialog.accept_structure, Qt.MouseButton.LeftButton)

    automate_modal(monkeypatch, app, StructureBuilderDialog, window.build_with_ai, start,
                   lambda d: not d._pending and d.structure is not None, finish)
    wait_for(app, lambda: not window._tasks and window._structure.id != original.id)
    assert len(service.list_structures(project["id"])) == 2
    assert window._structure.parent_id is None


def test_ai_current_structure_chain_retains_parent_and_undo(product, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.ui.workflows import StructureBuilderDialog

    app, window, service = product
    _, original = project_with_structure(product)

    def start(dialog):
        dialog.source_mode.setCurrentIndex(dialog.source_mode.findData("current"))
        dialog.query.setText("当前结构，将第1个原子替换为P")
        QTest.mouseClick(dialog.generate, Qt.MouseButton.LeftButton)

    def finish(dialog):
        assert dialog.structure.sites[0].symbol == "P"
        assert dialog.structure.parent_id == original.id
        QTest.mouseClick(dialog.accept_structure, Qt.MouseButton.LeftButton)

    automate_modal(monkeypatch, app, StructureBuilderDialog, window.build_with_ai, start,
                   lambda d: not d._pending and d.structure is not None, finish)
    wait_for(app, lambda: not window._tasks and window._structure.id != original.id)
    window.undo()
    assert window._structure.id == original.id
    assert service.get_structure(original.id).sites[0].symbol == "Si"


def test_ai_switch_source_invalidates_previous_result(product):
    from matwork.ui.workflows import StructureBuilderDialog

    app, window, _ = product
    project_with_structure(product)
    window.viewer.select_ids([window._structure.sites[0].atom_id])
    dialog = StructureBuilderDialog(window)
    dialog.show()
    dialog.query.setText("Si bulk")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    previous = dialog.structure.id
    dialog.source_mode.setCurrentIndex(dialog.source_mode.findData("current"))
    assert dialog.structure.id == previous
    assert not dialog.accept_structure.isEnabled()
    assert not dialog.update_preview.isEnabled()
    dialog.rebuild()
    assert not dialog._pending and dialog.structure.id == previous
    dialog.reject()


def test_ai_changed_instruction_or_example_cannot_accept_old_structure(product):
    from matwork.ui.workflows import StructureBuilderDialog

    app, window, _ = product
    project_with_structure(product)
    dialog = StructureBuilderDialog(window)
    dialog.show()
    dialog.query.setText("Si bulk")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    original = dialog.structure
    dialog.query.setText("Si bulk 2x2x2")
    assert not dialog.accept_structure.isEnabled()
    assert dialog.structure.id == original.id
    dialog.rebuild()
    assert not dialog._pending
    assert not dialog.accept_structure.isEnabled()
    assert dialog.structure.id == original.id
    dialog.query.setText("Si bulk")
    assert dialog.accept_structure.isEnabled()
    dialog.examples.setCurrentIndex(2)
    assert not dialog.accept_structure.isEnabled()
    assert dialog.structure.id == original.id
    dialog.reject()


def test_material_switch_clears_previous_internal_coordinates(product):
    from matwork.ui.modeling import ModelingDialog

    _, window, _ = product
    project_with_structure(product)
    dialog = ModelingDialog(window)
    dialog.material.setCurrentIndex(dialog.material.findData("GaN"))
    dialog.lattice_a.setValue(3.189)
    dialog.lattice_c.setValue(5.185)
    dialog.internal_u.setValue(.377)
    dialog.material.setCurrentIndex(dialog.material.findData("AlN"))
    assert dialog.lattice_c.value() == 0
    assert dialog.internal_u.value() == 0
    dialog.lattice_a.setValue(3.112)
    dialog.preview()
    assert not dialog._pending
    assert dialog.structure is None
    assert not dialog.apply_button.isEnabled()
    dialog.reject()
