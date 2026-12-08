"""Real native surface controls; no scientific engine or AI is invoked."""
import os

import pytest
from test_product_ui import project_with_structure, wait_for

pytest_plugins = ["test_product_ui"]
pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")


def test_surface_controls_generate_typed_settings_and_preserve_draft(product):
    app, window, _ = product
    project_with_structure(product)
    window.qe_spin.setCurrentIndex(1)
    window.qe_total_mag.setText("1")
    window.qe_start_mag.setPlainText("Si=0.25")
    window.qe_dipole.setCurrentIndex(1)
    request = window._request()
    assert request.qe.total_magnetization == 1 and request.qe.starting_magnetization == {"Si": .25}
    assert request.qe.dipole_correction is True
    draft = window._capture_parameters()
    window.qe_spin.setCurrentIndex(0)
    assert not window.qe_total_mag.isEnabled()
    window.qe_start_mag.clear()
    window._restore_parameters(draft)
    assert window.qe_total_mag.isEnabled() and window._capture_parameters() == draft
    window.parameter_save_timer.stop()
    window.qe_dipole.setCurrentIndex(0)
    assert window.parameter_save_timer.isActive()
    assert not window.qe_dipole_pos.isEnabled()
    wait_for(app, lambda: not window._tasks)


