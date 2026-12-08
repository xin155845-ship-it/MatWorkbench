"""Appearance contracts and opt-in real Qt/VTK regression coverage."""
from __future__ import annotations

import json
import os
from time import monotonic

import numpy as np
import pytest
from pydantic import ValidationError

from matwork.ui.appearance import (
    AppearanceSettings,
    ViewerAppearance,
    load_appearance,
    load_appearance_with_status,
    save_appearance,
)


@pytest.mark.parametrize("changes", [{"representation": "density"}, {"atom_scale": float("nan")},
                                      {"atom_scale": 0.1}, {"bond_radius": 8}, {"atom_color": "red"},
                                      {"background_color": "#abcd"}, {"unknown": True}])
def test_invalid_visual_preferences_are_rejected(changes):
    with pytest.raises(ValidationError):
        ViewerAppearance(**changes)


def test_workspace_preferences_are_atomic_and_independent(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    selected = AppearanceSettings(theme="dark", density="compact", font_size=12, reduced_motion=True,
                                  viewer=ViewerAppearance(background_mode="solid", background_color="#efeeee"))
    target = save_appearance(left, selected)
    assert target == left / "appearance.json"
    assert load_appearance(left) == selected
    assert load_appearance(right) == AppearanceSettings()
    assert not list(left.glob(".appearance-*.tmp"))
    assert json.loads(target.read_text("utf-8"))["viewer"]["background_color"] == "#efeeee"
    assert not right.exists()


def test_unreadable_or_future_preferences_are_preserved(tmp_path):
    path = tmp_path / "appearance.json"
    for text in ('{"schema_version":99}', '{"theme": "invalid"}', 'broken-json'):
        path.write_text(text, encoding="utf-8")
        value, warning = load_appearance_with_status(tmp_path)
        assert value == AppearanceSettings()
        assert "原文件已保留" in warning
        assert path.read_text("utf-8") == text


def test_invalid_save_does_not_replace_working_preferences(tmp_path):
    path = save_appearance(tmp_path, AppearanceSettings(theme="dark"))
    content = path.read_bytes()
    with pytest.raises(ValidationError):
        save_appearance(tmp_path, {"theme": "not-a-theme"})
    assert path.read_bytes() == content


def test_updates_validate_instead_of_bypassing_schema():
    preferences = AppearanceSettings()
    with pytest.raises(ValidationError):
        preferences.updated(font_size=30)
    with pytest.raises(ValidationError):
        preferences.viewer.updated(bond_radius=-1)
    assert preferences.theme == "light"


def test_model_radii_and_colors_have_explicit_semantics():
    from ase.data import atomic_numbers, vdw_radii

    from matwork.ui.viewer import atom_display_colors, atom_display_radii

    symbols = ["Si", "O", "H", "Ga"]
    settings = ViewerAppearance()
    assert np.all(atom_display_radii(symbols, settings.updated(atom_scale=2))
                  == atom_display_radii(symbols, settings) * 2)
    assert atom_display_radii(["Si"], settings.updated(representation="space_filling"))[0] == vdw_radii[atomic_numbers["Si"]]
    uniform = atom_display_colors(symbols, settings.updated(color_scheme="monochrome", atom_color="#112233"))
    assert uniform.tolist() == [[17, 34, 51]] * len(symbols)
    assert atom_display_colors(symbols, settings).dtype == np.uint8
    assert len({tuple(row) for row in atom_display_colors(symbols, settings.updated(color_scheme="element"))}) == len(symbols)


def test_theme_tokens_supply_all_native_roles():
    from matwork.ui.style import stylesheet, theme_tokens

    for theme in ("light", "dark", "minimal"):
        token = theme_tokens(theme)
        assert token.text != token.surface
        assert token.muted != token.surface
        assert token.disabled_text != token.disabled
        sheet = stylesheet({"theme": theme, "font_size": 12, "density": "compact"})
        assert "QMenu" in sheet and "QHeaderView" in sheet and "QRadioButton" in sheet
        assert "12pt" in sheet
        assert token.surface in sheet


gui_only = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires real native Qt/VTK rendering")


@pytest.fixture
def native_viewer():
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from matwork.ui.style import apply_theme
    from matwork.ui.viewer import StructureViewer

    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    viewer = StructureViewer()
    viewer.resize(850, 600)
    viewer.show()
    app.processEvents()
    QTest.qWait(80)
    yield app, viewer
    viewer.close()
    app.processEvents()
    apply_theme(app)


@gui_only
def test_empty_native_viewport_survives_failed_preview_clear_and_redisplay(native_viewer, tmp_path):
    """A failed request has no model; its empty UI must never expose OpenGL."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from matwork.science.structures import build_si_bulk

    app, viewer = native_viewer
    # This case compares real desktop pixels, so a different foreground app
    # must not cover the isolated test viewport. The flag dies with this window.
    viewer.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    viewer.show()
    viewer.resize(520, 370)
    viewer.raise_()
    viewer.activateWindow()
    QTest.qWait(80)
    renders = []
    viewer.vtk.GetRenderWindow().AddObserver("StartEvent", lambda *_: renders.append(True))

    def capture_screen(name):
        # Capture the actual desktop pixels, including the native OpenGL child.
        # QWidget.grab() deliberately is not used for this regression.
        point = viewer.mapToGlobal(QPoint(0, 0))
        pixmap = viewer.screen().grabWindow(0, point.x(), point.y(), viewer.width(), viewer.height())
        assert not pixmap.isNull()
        assert pixmap.save(str(tmp_path / f"{name}.png"))
        return pixmap.toImage()

    assert not viewer._initialized
    assert not viewer.vtk.isVisible()
    assert viewer.empty_state.isVisible()
    assert not viewer.representation_combo.isEnabled()
    empty_before = capture_screen("empty-before-request")

    # The failed-request path asks for a repaint, but cannot create a GL frame.
    viewer.render()
    viewer.clear_structure()
    viewer.resize(480, 340)
    app.processEvents()
    QTest.qWait(80)
    assert not viewer._initialized
    assert not renders
    capture_screen("empty-after-failure")
    with pytest.raises(ValueError, match="没有可导出"):
        viewer.save_image(tmp_path / "invalid-empty.png")

    viewer.set_structure(build_si_bulk())
    app.processEvents()
    QTest.qWait(100)
    assert viewer._initialized
    assert viewer.vtk.isVisible() and viewer.vtk.render_ready
    assert not viewer.empty_state.isVisible()
    assert renders
    capture_screen("model")

    viewer.clear_structure()
    app.processEvents()
    QTest.qWait(80)
    assert not viewer.vtk.isVisible()
    assert not viewer.vtk.render_ready
    assert viewer.empty_state.isVisible()
    assert not viewer.orientation.GetEnabled()
    render_count = len(renders)
    viewer.render()
    viewer.resize(520, 370)
    app.processEvents()
    QTest.qWait(80)
    assert len(renders) == render_count
    empty_after = capture_screen("cleared")
    # Check the real empty viewport pixels, excluding the native frame corners
    # and toolbar focus decorations. A stale GL surface fails this comparison.
    scale = empty_after.width() / viewer.width()
    top = viewer.viewport.y() + 4
    region = (int(4 * scale), int(top * scale),
              int((viewer.width() - 8) * scale), int((viewer.height() - top - 4) * scale))
    assert empty_before.copy(*region) == empty_after.copy(*region)

    viewer.set_structure(build_si_bulk(a=5.5))
    app.processEvents()
    QTest.qWait(80)
    assert viewer.vtk.render_ready and viewer.vtk.isVisible()
    assert viewer.orientation.GetEnabled()
    viewer.hide()
    app.processEvents()
    assert not viewer.vtk.render_ready
    render_count = len(renders)
    viewer.render()
    app.processEvents()
    assert len(renders) == render_count
    viewer.show()
    viewer.raise_()
    viewer.activateWindow()
    QTest.qWait(100)
    assert viewer.vtk.render_ready
    assert len(renders) > render_count
    capture_screen("model-reshown")

    # Closing after clear must also discard a frame queued before the clear.
    render_count = len(renders)
    viewer.render()
    viewer.clear_structure()
    viewer.close()
    viewer.close()
    app.processEvents()
    assert viewer._closed and not viewer.vtk.render_ready
    assert len(renders) == render_count
    with pytest.raises(ValueError, match="已关闭"):
        viewer.save_image(tmp_path / "invalid-closed.png")


@gui_only
def test_initial_geometry_waits_until_viewer_is_embedded_and_visible():
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QHBoxLayout, QWidget

    from matwork.science.structures import build_si_bulk
    from matwork.ui.viewer import StructureViewer

    app = QApplication.instance() or QApplication([])
    viewer = StructureViewer()
    container = QWidget()
    try:
        viewer.set_structure(build_si_bulk())
        app.processEvents()
        assert not viewer._initialized
        QHBoxLayout(container).addWidget(viewer)
        container.resize(520, 380)
        container.show()
        app.processEvents()
        QTest.qWait(80)
        assert viewer._initialized
        assert viewer.vtk.render_ready
        assert viewer.vtk.GetRenderWindow().GetSize()[0] > 0
    finally:
        viewer.close()
        container.close()
        app.processEvents()


@gui_only
def test_real_renderer_preserves_scientific_data_and_selection(native_viewer, tmp_path):
    from PySide6.QtTest import QTest
    from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper

    from matwork.science.structures import build_si_bulk, fix_sites

    app, viewer = native_viewer
    original = build_si_bulk()
    original = fix_sites(original, [original.sites[0].atom_id], fixed=True)
    snapshot = original.model_dump(mode="json")
    viewer.set_structure(original)
    viewer.select_ids([original.sites[0].atom_id])
    camera = viewer.renderer.GetActiveCamera()
    camera_state = (camera.GetPosition(), camera.GetFocalPoint(), camera.GetParallelScale())
    accepted = []
    viewer.appearanceChanged.connect(accepted.append)
    for mode in ("ball_and_stick", "space_filling", "sticks", "wireframe"):
        viewer.set_appearance(viewer.appearance.updated(representation=mode, show_labels=True), emit=True)
        app.processEvents()
        QTest.qWait(20)
        target = tmp_path / f"{mode}.png"
        viewer.save_image(target)
        assert target.stat().st_size > 10000
        assert viewer.selected_ids == {original.sites[0].atom_id}
        assert viewer._constraint_actor is not None
        assert viewer._selection_actor is not None
        assert isinstance(viewer._atom_actor.GetMapper(), vtkGlyph3DMapper)
        assert (camera.GetPosition(), camera.GetFocalPoint(), camera.GetParallelScale()) == camera_state
    assert accepted
    assert original.model_dump(mode="json") == snapshot
    viewer.clear_structure()
    assert viewer.renderer.GetActors().GetNumberOfItems() == 0
    assert not viewer._actors
    assert viewer.selected_ids == set()


@gui_only
def test_background_and_actions_apply_without_resetting_camera(native_viewer):
    from matwork.science.structures import build_si_bulk

    _, viewer = native_viewer
    viewer.set_structure(build_si_bulk())
    camera = viewer.renderer.GetActiveCamera()
    before = camera.GetPosition()
    viewer.set_appearance({"background_mode": "solid", "background_color": "#ffffff", "show_axes": False,
                           "show_labels": True, "parallel_projection": False})
    assert viewer.renderer.GetBackground() == (1.0, 1.0, 1.0)
    assert not viewer.renderer.GetGradientBackground()
    assert not viewer.orientation.GetEnabled()
    assert not viewer._display_actions["parallel_projection"].isChecked()
    assert camera.GetPosition() == before
    viewer.cell_button.setChecked(False)
    assert not viewer.appearance.show_cell
    assert not viewer._display_actions["show_cell"].isChecked()
    viewer.representation_combo.setCurrentIndex(viewer.representation_combo.findData("wireframe"))
    assert viewer.appearance.representation == "wireframe"


@gui_only
def test_actual_atom_picking_stays_stable_across_representations(native_viewer):
    from matwork.science.structures import build_si_bulk

    app, viewer = native_viewer
    structure = build_si_bulk()
    viewer.set_structure(structure)
    for mode in ("ball_and_stick", "space_filling", "sticks", "wireframe"):
        viewer.set_appearance(viewer.appearance.updated(representation=mode))
        app.processEvents()
        position = viewer._positions[0]
        viewer.renderer.SetWorldPoint(*position, 1.0)
        viewer.renderer.WorldToDisplay()
        x, y, _ = viewer.renderer.GetDisplayPoint()
        viewer.pick_at(x, y)
        assert len(viewer.selected_ids) == 1
        selected = next(iter(viewer.selected_ids))
        assert selected in {site.atom_id for site in structure.sites}
        viewer.pick_at(x, y, additive=True)
        assert not viewer.selected_ids


@gui_only
def test_native_themes_and_reversible_dialog(native_viewer):
    from PySide6.QtGui import QPalette

    from matwork.ui.style import apply_theme, theme_tokens
    from matwork.ui.viewer import DisplaySettingsDialog

    app, viewer = native_viewer
    for theme in ("light", "dark", "minimal"):
        settings = AppearanceSettings(theme=theme, font_size=11, density="compact", reduced_motion=True)
        apply_theme(app, settings)
        app.processEvents()
        assert app.palette().color(QPalette.ColorRole.Window).name() == theme_tokens(theme).background
        assert app.palette().color(QPalette.ColorRole.Text).name() == theme_tokens(theme).text
        assert app.property("matworkReducedMotion") is True
        assert app.font().pointSize() == 11
    before = viewer.display_settings()
    dialog = DisplaySettingsDialog(viewer.appearance, viewer)
    previews = []
    dialog.previewChanged.connect(previews.append)
    dialog.scheme.setCurrentIndex(dialog.scheme.findData("monochrome"))
    dialog.atom_scale.setValue(1.4)
    assert dialog.value().atom_scale == 1.4
    assert previews
    dialog.reject()
    assert viewer.display_settings() == before
    dialog.deleteLater()


@gui_only
def test_large_structure_retains_batched_actors(native_viewer):
    from matwork.science.structures import build_si_bulk, make_supercell

    app, viewer = native_viewer
    structure = make_supercell(build_si_bulk(), (9, 9, 9))
    start = monotonic()
    viewer.set_appearance(viewer.appearance.updated(show_labels=True))
    viewer.set_structure(structure)
    app.processEvents()
    elapsed = monotonic() - start
    assert len(structure.sites) > 5000
    assert len(viewer._actors) <= 3
    assert "超过5,000原子" in viewer.footer.text()
    assert "已隐藏标签" in viewer.footer.text()
    # A generous failure bound catches accidental per-atom actors and N² loops;
    # measured timings are reported separately, not an FPS or solver benchmark.
    assert elapsed < 20


@gui_only
def test_live_display_preview_cancel_and_accept_are_transactional(native_viewer):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from matwork.ui.viewer import DisplaySettingsDialog

    app, viewer = native_viewer
    initial = viewer.display_settings()
    committed = []
    viewer.appearanceChanged.connect(committed.append)

    def cancel_edit():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, DisplaySettingsDialog)
        dialog.atom_scale.setValue(1.6)
        assert viewer.appearance.atom_scale == 1.6
        assert not committed
        dialog.reject()

    QTimer.singleShot(60, cancel_edit)
    viewer.show_display_settings()
    assert viewer.display_settings() == initial
    assert not committed

    def accept_edit():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, DisplaySettingsDialog)
        dialog.atom_scale.setValue(1.6)
        assert viewer.appearance.atom_scale == 1.6
        assert not committed
        dialog.accept()

    QTimer.singleShot(60, accept_edit)
    viewer.show_display_settings()
    app.processEvents()
    assert viewer.appearance.atom_scale == 1.6
    assert len(committed) == 1
    assert committed[0]["atom_scale"] == 1.6
