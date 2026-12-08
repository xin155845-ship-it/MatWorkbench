"""Numerical and artifact checks; no GUI or fabricated engine observables."""
from __future__ import annotations

import csv
import io
import json
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import CancelledError, ThreadPoolExecutor

import numpy as np
import pytest
from matplotlib import rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from pydantic import ValidationError

from matwork.science import plotting
from matwork.science.parsers import parse_lammps, parse_qe
from matwork.science.plotting import PlotSettings, available_plots, build_plot, export_plot, render_preview_png


def md_result(**updates):
    result = {"engine": "lammps", "execution_complete": True, "scientific_status": "warning",
              "series": {"step": [0, 10, 20, 0, 10, 10, 20, 30, 40],
                         "temperature_k": [100, 110, 120, 130, 140, 150, float("nan"), 170, 180],
                         "phase_index": [0, 0, 0, 0, 0, 1, 1, 1, 1]},
              "metadata": {"unit_style": "metal", "phases": ["nvt", "nve"]}}
    result.update(updates)
    return result


def qe_result():
    return parse_qe("""Program PWSCF
 Self-consistent Calculation
 estimated scf accuracy < 0.01 Ry
 estimated scf accuracy < 0.000001 Ry
 ! total energy = -10.0000000 Ry
 convergence has been achieved
 JOB DONE.
 """)


def xy(figure):
    return [(line.get_xdata().tolist(), line.get_ydata().tolist()) for line in figure.axes[0].lines]


def test_qe_real_parser_only_observed_quantities_and_record_indices():
    result = qe_result()
    descriptors = available_plots(result)
    assert [item.key for item in descriptors] == ["scf_error_ry", "energy_ev"]
    assert descriptors[0].unit == "Ry"
    figure = build_plot(result, PlotSettings(plot_key="scf_error_ry"))
    assert xy(figure) == [([1.0, 2.0], [0.01, 0.000001])]
    assert "record index" in figure.axes[0].get_xlabel()
    assert "iteration" not in figure.axes[0].get_xlabel().lower()
    assert figure.axes[0].get_yscale() == "log"
    assert any("not a global SCF iteration" in note for note in figure.matwork_plot_info["notes"])
    energy = build_plot(result, PlotSettings(plot_key="energy_ev"))
    assert energy.axes[0].get_yscale() == "linear"
    assert energy.axes[0].lines[0].get_marker() == "o"
    assert energy.axes[0].lines[0].get_ydata()[0] == result.energy_ev


def test_md_breaks_phase_reset_duplicate_step_and_nan_without_changing_values():
    data = md_result()
    figure = build_plot(data, PlotSettings(plot_key="temperature_k"))
    assert xy(figure) == [([0, 10, 20], [100, 110, 120]), ([0, 10], [130, 140]),
                          ([10], [150]), ([30, 40], [170, 180])]
    assert "Engine step" == figure.axes[0].get_xlabel()
    assert data["series"]["temperature_k"][2] == 120
    assert np.isnan(data["series"]["temperature_k"][6])
    assert [text.get_text() for text in figure.axes[0].get_legend().get_texts()] == ["NVT", "NVE"]


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), -float("inf")])
def test_missing_and_nonfinite_coordinates_interrupt_lines(invalid):
    result = md_result(series={"step": [0, 1, 2, 3, 4], "temperature_k": [1, 2, invalid, 4, 5], "phase_index": [0] * 5})
    figure = build_plot(result, PlotSettings(plot_key="temperature_k"))
    assert xy(figure) == [([0, 1], [1, 2]), ([3, 4], [4, 5])]
    result["series"] = {"step": [0, 1, invalid, 3, 4], "temperature_k": [1, 2, 3, 4, 5], "phase_index": [0] * 5}
    assert xy(build_plot(result, PlotSettings(plot_key="temperature_k"))) == [([0, 1], [1, 2]), ([3, 4], [4, 5])]


def test_same_phase_step_reset_is_split():
    result = md_result(series={"step": [0, 10, 0, 10], "temperature_k": [1, 2, 3, 4], "phase_index": [0] * 4})
    assert xy(build_plot(result, PlotSettings(plot_key="temperature_k"))) == [([0, 10], [1, 2]), ([0, 10], [3, 4])]


def test_phase_change_at_increasing_steps_is_split():
    result = md_result(series={"step": [0, 10, 20, 30], "temperature_k": [1, 2, 3, 4], "phase_index": [0, 0, 1, 1]})
    assert xy(build_plot(result, PlotSettings(plot_key="temperature_k"))) == [([0, 10], [1, 2]), ([20, 30], [3, 4])]


def test_unalignable_columns_not_mispaired_with_earlier_steps():
    result = md_result(series={"step": [0, 1, 2], "temperature_k": [300, 310]})
    assert available_plots(result) == []
    with pytest.raises(ValueError, match="可对齐"):
        build_plot(result, PlotSettings(plot_key="temperature_k"))


def test_discarded_rows_render_as_points_only_and_never_hide_singletons():
    result = md_result(metadata={"unit_style": "metal", "nonfinite_thermo": True})
    figure = build_plot(result, PlotSettings(plot_key="temperature_k", show_markers=False))
    assert figure.matwork_plot_info["points_only"] is True
    assert sum(len(line.get_xdata()) for line in figure.axes[0].lines) == 8
    assert all(line.get_marker() != "None" for line in figure.axes[0].lines)
    assert all(line.get_linestyle() == "None" for line in figure.axes[0].lines)


def test_unalignable_or_invalid_phase_does_not_connect_unrelated_stages():
    result = md_result(series={"step": [0, 1, 2], "temperature_k": [1, 2, 3], "phase_index": [0]})
    figure = build_plot(result, PlotSettings(plot_key="temperature_k"))
    assert sum(len(line.get_xdata()) for line in figure.axes[0].lines) == 3
    assert all(line.get_linestyle() == "None" for line in figure.axes[0].lines)
    result["series"]["phase_index"] = [0, float("nan"), 0]
    figure = build_plot(result, PlotSettings(plot_key="temperature_k"))
    assert sum(len(line.get_xdata()) for line in figure.axes[0].lines) == 3
    assert all(line.get_linestyle() == "None" for line in figure.axes[0].lines)


@pytest.mark.parametrize("phases", [None, [-1, -1, -1], [0, -1, 1], [0, 0.5, 1]])
def test_unidentified_phases_never_join_continuous_steps(phases):
    series = {"step": [0, 10, 20], "temperature_k": [300, 310, 320]}
    if phases is not None:
        series["phase_index"] = phases
    figure = build_plot(md_result(series=series), PlotSettings(plot_key="temperature_k", show_markers=False))
    assert figure.matwork_plot_info["points_only"] is True
    assert sum(len(line.get_xdata()) for line in figure.axes[0].lines) == 3
    assert all(line.get_linestyle() == "None" and line.get_marker() for line in figure.axes[0].lines)
    assert any("no verified phase identity" in note for note in figure.matwork_plot_info["notes"])


def test_lammps_unknown_units_are_explicit_and_never_invent_ev():
    result = parse_lammps("""LAMMPS (2 Aug 2023)
Step Temp PotEng Press
0 300 -12 1
10 310 -11 2
Total wall time: 0:00:01
""")
    choices = {item.key: item for item in available_plots(result)}
    assert set(choices) == {"raw_temperature", "raw_potential_energy", "raw_pressure"}
    assert choices["raw_potential_energy"].unit is None
    assert choices["raw_potential_energy"].unit_trust == "unverified"
    assert "eV" not in choices["raw_potential_energy"].y_label
    figure = build_plot(result, PlotSettings(plot_key="raw_potential_energy"))
    assert "unit unverified" in figure.axes[0].get_ylabel()
    assert xy(figure) == [([0, 10], [-12, -11])]


def test_physical_suffix_without_metal_evidence_is_not_trusted():
    result = md_result(metadata={})
    descriptor = available_plots(result)[0]
    assert descriptor.unit is None and descriptor.unit_trust == "unverified"


def test_two_force_definitions_stay_distinct():
    result = md_result(series={"step": [0, 1], "max_force_ev_a": [0.2, 0.1], "max_force_component_ev_a": [0.15, 0.08]})
    descriptors = available_plots(result)
    assert len(descriptors) == 2
    assert "norm" in descriptors[0].y_label
    assert "component" in descriptors[1].y_label


def test_mobile_force_definition_is_preserved_in_label():
    result = md_result(series={"step": [0, 1], "max_force_ev_a": [0.2, 0.1]},
                       metadata={"unit_style": "metal", "max_force_definition": "maximum_mobile_atomic_force_vector_norm"})
    descriptor = available_plots(result)[0]
    assert "mobile-atom" in descriptor.y_label
    assert "可动原子" in descriptor.y_label_zh


def test_qe_discarded_nonfinite_records_are_points_only():
    result = qe_result().model_dump()
    result["warnings"] = ["日志包含无法解释的非有限数值，已跳过对应量"]
    figure = build_plot(result, PlotSettings(plot_key="scf_error_ry", show_markers=False))
    assert figure.matwork_plot_info["points_only"] is True
    assert all(line.get_linestyle() == "None" for line in figure.axes[0].lines)
    assert sum(len(line.get_xdata()) for line in figure.axes[0].lines) == 2


@pytest.mark.parametrize("result", [{}, {"engine": "qe", "series": {}},
                                    {"engine": "qe", "series": {"scf_error_ry": [float("nan")]}},
                                    {"engine": "qe", "series": {"bands": [1, 2], "dos": [1, 2]}},
                                    {"engine": "unknown", "series": {"energy_ev": [1, 2]}}])
def test_no_plots_from_absent_unsupported_or_invalid_data(result):
    assert available_plots(result) == []
    with pytest.raises(ValueError):
        build_plot(result, PlotSettings(plot_key="energy_ev"))


def test_log_scale_excludes_nonpositive_records_without_losing_them(tmp_path):
    result = {"engine": "qe", "series": {"scf_error_ry": [0.1, 0.01, 0, -1, 0.0001, 0.00001]}}
    figure = build_plot(result, PlotSettings(plot_key="scf_error_ry"))
    assert figure.axes[0].get_yscale() == "linear"
    settings = PlotSettings(plot_key="scf_error_ry", y_scale="log")
    assert xy(build_plot(result, settings)) == [([1, 2], [0.1, 0.01]), ([5, 6], [0.0001, 0.00001])]
    exported = export_plot(result, settings, tmp_path / "log.svg")
    with exported.csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[2]["y"] == "0.0" and rows[3]["y"] == "-1.0"
    assert rows[2]["plotted"] == "False" and rows[3]["exclusion"] == "nonpositive_on_log_axis"
    result["series"]["scf_error_ry"] = [0, -1]
    with pytest.raises(ValueError, match="大于0"):
        build_plot(result, settings)


@pytest.mark.parametrize("dpi", [300, 600])
def test_png_physical_size_dpi_raw_values_and_provenance(tmp_path, dpi):
    result = md_result()
    settings = PlotSettings(plot_key="temperature_k", width_mm=85, height_mm=65, dpi=dpi)
    exported = export_plot(result, settings, tmp_path / f"temperature-{dpi}.png",
                           context={"run_id": "test-run", "source_id": "test-log", "api_key": "never-export"})
    assert all(path.exists() for path in exported.paths)
    with Image.open(exported.image) as image:
        assert abs(image.width - 85 / 25.4 * dpi) < 1
        assert abs(image.height - 65 / 25.4 * dpi) < 1
        assert image.info["dpi"][0] == pytest.approx(dpi, abs=0.02)
        assert image.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
    text = exported.metadata.read_text(encoding="utf-8")
    assert "never-export" not in text and "api_key" not in text
    manifest = json.loads(text)
    assert manifest["source"]["run_id"] == "test-run"
    assert manifest["source"]["source_id"] == "test-log"
    assert manifest["source"]["scientific_status"] == "warning"
    assert manifest["source"]["unit_trust"] == "verified"
    assert manifest["data"]["rows"] == 9 and manifest["data"]["displayed_points"] == 8
    assert manifest["data"]["segments"] == 4
    assert manifest["settings"] == settings.model_dump(mode="json")
    with exported.csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    assert rows[6]["y"] == "NaN" and rows[6]["segment_id"] == ""
    assert [float(row["y"]) for row in rows[:6]] == result["series"]["temperature_k"][:6]
    assert not list(tmp_path.glob(".matwork-plot-*"))


def test_svg_retains_editable_text_and_exact_mm_size_and_label_overrides(tmp_path):
    settings = PlotSettings(plot_key="energy_ev", width_mm=90, height_mm=70, title="Energy records",
                            x_label="Observed record", y_label="Custom energy label", palette="monochrome")
    exported = export_plot(qe_result(), settings, tmp_path / "energy.svg")
    root = ET.parse(exported.image).getroot()
    text_values = ["".join(item.itertext()) for item in root.iter("{http://www.w3.org/2000/svg}text")]
    assert "Observed record" in text_values and "Custom energy label" in text_values
    assert "Energy records" in text_values
    assert float(root.attrib["width"].removesuffix("pt")) == pytest.approx(90 / 25.4 * 72, abs=0.001)
    manifest = json.loads(exported.metadata.read_text(encoding="utf-8"))
    assert manifest["label_overrides"] == {"x_label": "Observed record", "y_label": "Custom energy label"}
    assert manifest["descriptor"]["unit"] == "eV"
    assert manifest["image"]["svg_text_editable"] is True


def test_pdf_is_real_vector_document(tmp_path):
    exported = export_plot(qe_result(), PlotSettings(plot_key="scf_error_ry"), tmp_path / "accuracy.pdf")
    content = exported.image.read_bytes()
    assert content.startswith(b"%PDF-")
    assert b"/Type /Page" in content and b"/Font" in content
    assert json.loads(exported.metadata.read_text(encoding="utf-8"))["image"]["dpi"] is None


def test_export_replaces_all_artifacts_after_success(tmp_path):
    for suffix in (".svg", ".csv", ".plot.json"):
        (tmp_path / ("old" + suffix)).write_text("previous", encoding="utf-8")
    exported = export_plot(qe_result(), PlotSettings(plot_key="energy_ev"), tmp_path / "old.svg")
    assert all(path.read_bytes() != b"previous" for path in exported.paths)


def test_render_failure_preserves_existing_artifacts(tmp_path, monkeypatch):
    paths = [tmp_path / ("old" + suffix) for suffix in (".svg", ".csv", ".plot.json")]
    for index, path in enumerate(paths):
        path.write_text(f"previous-{index}", encoding="utf-8")
    def fail(*args, **kwargs):
        raise OSError("simulated renderer failure")
    monkeypatch.setattr(Figure, "savefig", fail)
    with pytest.raises(OSError, match="renderer failure"):
        export_plot(qe_result(), PlotSettings(plot_key="energy_ev"), paths[0])
    assert [path.read_text(encoding="utf-8") for path in paths] == [f"previous-{index}" for index in range(3)]
    assert not list(tmp_path.glob(".matwork-plot-*"))


def test_commit_failure_rolls_back_all_preexisting_artifacts(tmp_path, monkeypatch):
    paths = [tmp_path / ("old" + suffix) for suffix in (".svg", ".csv", ".plot.json")]
    for index, path in enumerate(paths):
        path.write_text(f"previous-{index}", encoding="utf-8")
    replace = plotting.os.replace
    failed = False
    def fail_main_once(source, target):
        nonlocal failed
        if target == paths[0] and not failed:
            failed = True
            raise OSError("simulated main commit failure")
        return replace(source, target)
    monkeypatch.setattr(plotting.os, "replace", fail_main_once)
    with pytest.raises(OSError, match="commit failure"):
        export_plot(qe_result(), PlotSettings(plot_key="energy_ev"), paths[0])
    assert [path.read_text(encoding="utf-8") for path in paths] == [f"previous-{index}" for index in range(3)]
    assert not list(tmp_path.glob(".matwork-plot-*"))


def test_cancel_before_export_or_commit_keeps_existing_image(tmp_path, monkeypatch):
    path = tmp_path / "cancel.png"
    path.write_bytes(b"previous")
    event = threading.Event()
    event.set()
    with pytest.raises(CancelledError):
        export_plot(qe_result(), PlotSettings(plot_key="energy_ev"), path, cancel_event=event)
    event.clear()
    savefig = Figure.savefig
    def cancel_after_render(self, *args, **kwargs):
        result = savefig(self, *args, **kwargs)
        event.set()
        return result
    monkeypatch.setattr(Figure, "savefig", cancel_after_render)
    with pytest.raises(CancelledError):
        export_plot(qe_result(), PlotSettings(plot_key="energy_ev"), path, cancel_event=event)
    assert path.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".matwork-plot-*"))


@pytest.mark.parametrize("settings", [{"dpi": 72}, {"width_mm": float("nan")}, {"height_mm": 5},
                                      {"font_size": 0}, {"title": "bad\x00text"}, {"plot_key": ""}])
def test_settings_reject_invalid_values(settings):
    with pytest.raises(ValidationError):
        PlotSettings(**{"plot_key": "energy_ev", **settings})


def test_build_and_export_restore_global_style(tmp_path):
    before = dict(rcParams)
    settings = PlotSettings(plot_key="energy_ev", language="zh", show_grid=True)
    figure = build_plot(qe_result(), settings)
    assert figure.axes[0].get_ylabel() == "总能量（eV）"
    assert dict(rcParams) == before
    export_plot(qe_result(), settings, tmp_path / "style.svg")
    assert dict(rcParams) == before


def test_worker_preview_keeps_size_info_and_shares_export_lock(tmp_path):
    result = qe_result()
    settings = PlotSettings(plot_key="scf_error_ry")
    before = dict(rcParams)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(render_preview_png, result, settings, dpi=150, include_info=True)
        second = pool.submit(export_plot, result, settings, tmp_path / "concurrent.svg")
        third = pool.submit(render_preview_png, result, settings, dpi=120)
        content, info = first.result()
        assert second.result().image.exists()
        assert third.result().startswith(b"\x89PNG")
    with Image.open(io.BytesIO(content)) as image:
        assert abs(image.width - 85 / 25.4 * 150) < 1
    assert info["descriptor"]["unit"] == "Ry"
    assert info["y_scale"] == "log"
    assert dict(rcParams) == before


@pytest.mark.parametrize("dpi", [300, 600])
def test_preview_raster_resolution_matches_screen_request_without_changing_export_settings(dpi):
    settings = PlotSettings(plot_key="scf_error_ry", dpi=300)
    before = settings.model_dump()
    content = render_preview_png(qe_result(), settings, dpi=dpi)
    with Image.open(io.BytesIO(content)) as image:
        assert abs(image.width - 85 / 25.4 * dpi) < 1
        assert abs(image.height - 65 / 25.4 * dpi) < 1
        assert image.info["dpi"][0] == pytest.approx(dpi, abs=0.02)
    assert settings.model_dump() == before


@pytest.mark.parametrize("dpi", [59, 601, True])
def test_preview_dpi_outside_supported_screen_resolution_is_rejected(dpi):
    with pytest.raises(ValueError, match="60—600dpi"):
        render_preview_png(qe_result(), PlotSettings(plot_key="energy_ev"), dpi=dpi)


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("key", ["scf_error_ry", "energy_ev", "temperature_k", "potential_energy_ev",
                                  "kinetic_energy_ev", "total_energy_ev", "pressure_bar", "volume_a3",
                                  "max_force_ev_a", "max_force_component_ev_a"])
def test_single_column_default_labels_are_inside_actual_canvas(language, key):
    if key in ("scf_error_ry", "energy_ev"):
        result = qe_result()
    else:
        result = md_result(series={"step": [0, 100], key: [0.2, 0.1]})
    figure = build_plot(result, PlotSettings(plot_key=key, language=language))
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    width, height = canvas.get_width_height()
    # get_tightbbox includes labels and only ticks actually drawn inside the
    # view limits; dormant locator ticks outside the view are not rendered.
    bbox = figure.axes[0].get_tightbbox(renderer)
    assert bbox.x0 >= -1, (key, language, bbox)
    assert bbox.y0 >= -1, (key, language, bbox)
    assert bbox.x1 <= width + 1, (key, language, bbox)
    assert bbox.y1 <= height + 1, (key, language, bbox)


def test_invalid_format_parent_and_directory_targets_are_rejected(tmp_path):
    settings = PlotSettings(plot_key="energy_ev")
    with pytest.raises(ValueError, match="PNG"):
        export_plot(qe_result(), settings, tmp_path / "bad.jpg")
    with pytest.raises(ValueError, match="已存在"):
        export_plot(qe_result(), settings, tmp_path / "missing" / "bad.png")
    (tmp_path / "bad.csv").mkdir()
    with pytest.raises(ValueError, match="文件夹"):
        export_plot(qe_result(), settings, tmp_path / "bad.png")
