"""Publication figures from parsed records, without inventing missing physics.

This module deliberately does not import pyplot or a GUI backend.  A parser's
record index is not an SCF iteration or an ionic step.  Unknown LAMMPS units
remain unknown, and a figure's visual quality does not establish convergence.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import tempfile
import threading
from collections.abc import Mapping
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from matplotlib import __version__ as matplotlib_version
from matplotlib import rc_context
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field, field_validator

from matwork import __version__ as matwork_version
from matwork.models import ParsedResult


class PlotSettings(BaseModel):
    """Reproducible presentation choices; none of these transform the data."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    plot_key: str = Field(min_length=1, max_length=120)
    width_mm: float = Field(default=85, ge=60, le=300)
    height_mm: float = Field(default=65, ge=45, le=300)
    dpi: Literal[300, 600] = 300
    language: Literal["en", "zh"] = "en"
    font_size: float = Field(default=9, ge=6, le=24)
    line_width: float = Field(default=1.2, ge=0.4, le=4)
    title: str = Field(default="", max_length=180)
    x_label: str = Field(default="", max_length=180)
    y_label: str = Field(default="", max_length=180)
    palette: Literal["scientific", "colorblind", "monochrome"] = "scientific"
    show_grid: bool = False
    y_scale: Literal["auto", "linear", "log"] = "auto"
    show_markers: bool = True

    @field_validator("title", "x_label", "y_label")
    @classmethod
    def printable_labels(cls, value: str) -> str:
        if any(ord(char) < 32 and char != "\n" for char in value) or value.count("\n") > 2:
            raise ValueError("图中文字最多三行，不能包含控制字符")
        return value.strip()


@dataclass(frozen=True)
class PlotDescriptor:
    key: str
    label: str
    unit: str | None
    unit_trust: str
    x_label: str
    y_label: str
    x_label_zh: str
    y_label_zh: str


@dataclass(frozen=True)
class ExportedPlot:
    image: Path
    csv: Path
    metadata: Path

    @property
    def paths(self) -> tuple[Path, Path, Path]:
        return self.image, self.csv, self.metadata


@dataclass
class _PlotData:
    descriptor: PlotDescriptor
    x: np.ndarray
    y: np.ndarray
    phases: np.ndarray
    phase_names: list[str]
    segments: list[np.ndarray]
    segment_ids: list[int | None]
    exclusions: list[str]
    notes: list[str]
    y_scale: str
    points_only: bool
    payload: dict[str, Any]


_METRICS = {
    "energy_ev": ("总能量", "Total energy", "eV"),
    "scf_error_ry": ("SCF估计精度上界", "Estimated SCF accuracy", "Ry"),
    "temperature_k": ("温度", "Temperature", "K"),
    "potential_energy_ev": ("势能", "Potential energy", "eV"),
    "kinetic_energy_ev": ("动能", "Kinetic energy", "eV"),
    "total_energy_ev": ("总能量", "Total energy", "eV"),
    "pressure_bar": ("压力", "Pressure", "bar"),
    "volume_a3": ("体积", "Volume", "Å³"),
    "max_force_ev_a": ("最大原子受力矢量模", "Maximum atomic force norm", "eV/Å"),
    "max_force_component_ev_a": ("最大受力分量绝对值", "Max. |force component|", "eV/Å"),
}
_RAW_TO_CANONICAL = {
    "raw_temperature": "temperature_k", "raw_potential_energy": "potential_energy_ev",
    "raw_kinetic_energy": "kinetic_energy_ev", "raw_total_energy": "total_energy_ev",
    "raw_pressure": "pressure_bar", "raw_volume": "volume_a3",
    "raw_max_force": "max_force_ev_a", "raw_max_force_component": "max_force_component_ev_a",
}
_QE_KEYS = ("scf_error_ry", "energy_ev")
_MD_KEYS = tuple(key for key in _METRICS if key not in _QE_KEYS) + tuple(_RAW_TO_CANONICAL)
_PALETTES = {
    "scientific": ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#333333"),
    "colorblind": ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"),
    "monochrome": ("#202020",),
}
_PHASE_ZH = {"nvt": "NVT", "nve": "NVE", "npt": "NPT", "minimize": "最小化"}
_RENDER_LOCK = threading.RLock()
_EXPORT_LOCK = threading.Lock()


def _payload(result: ParsedResult | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(result, ParsedResult):
        return result.model_dump(mode="python")
    if not isinstance(result, Mapping):
        raise ValueError("绘图需要已解析的计算结果")
    for key in ("parsed_result", "result", "parsed"):
        if isinstance(result.get(key), Mapping):
            return dict(result[key])
    return dict(result)


def _array(value: Any) -> np.ndarray:
    if not isinstance(value, (list, tuple, np.ndarray)):
        return np.array([], dtype=float)
    try:
        array = np.asarray(value, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return np.array([], dtype=float)
    return array if array.ndim == 1 else np.array([], dtype=float)


def _descriptor(payload: dict, key: str) -> PlotDescriptor:
    canonical = _RAW_TO_CANONICAL.get(key, key)
    zh, en, unit = _METRICS[canonical]
    qe = payload.get("engine") == "qe"
    metadata = payload.get("metadata") or {}
    if canonical == "max_force_ev_a" and metadata.get("max_force_definition") == "maximum_mobile_atomic_force_vector_norm":
        zh, en = "最大可动原子受力矢量模", "Max. mobile-atom force norm"
    trusted = qe or (not key.startswith("raw_") and metadata.get("unit_style") == "metal")
    if not trusted:
        unit = None
    if qe:
        x_label = "Parsed SCF accuracy record index" if key == "scf_error_ry" else "Parsed energy record index"
        x_label_zh = "已解析SCF精度记录序号" if key == "scf_error_ry" else "已解析能量记录序号"
    else:
        x_label, x_label_zh = "Engine step", "引擎步号"
    y_label = f"{en} ({unit})" if unit else f"{en} (unit unverified)"
    y_label_zh = f"{zh}（{unit}）" if unit else f"{zh}（单位未核实）"
    return PlotDescriptor(key, y_label_zh, unit, "verified" if trusted else "unverified",
                          x_label, y_label, x_label_zh, y_label_zh)


def available_plots(result: ParsedResult | Mapping[str, Any]) -> list[PlotDescriptor]:
    """Return only supported, finite, positionally aligned parsed quantities.

    LAMMPS parsers can encounter different thermo columns in different blocks.
    A short column cannot safely be paired with the first N step records.
    """
    payload = _payload(result)
    series = payload.get("series") or {}
    engine = payload.get("engine")
    keys = _QE_KEYS if engine == "qe" else _MD_KEYS if engine == "lammps" else ()
    step = _array(series.get("step"))
    found = []
    for key in keys:
        values = _array(series.get(key))
        if not len(values) or not np.isfinite(values).any():
            continue
        if engine == "lammps" and (len(step) != len(values) or not (np.isfinite(step) & np.isfinite(values)).any()):
            continue
        found.append(_descriptor(payload, key))
    return found


def _prepare(result: ParsedResult | Mapping[str, Any], settings: PlotSettings) -> _PlotData:
    payload = _payload(result)
    choices = {item.key: item for item in available_plots(payload)}
    if settings.plot_key not in choices:
        raise ValueError("所选图种没有可用且可对齐的真实数据；不会补齐缺失值或生成模拟曲线")
    descriptor = choices[settings.plot_key]
    series = payload.get("series") or {}
    y = _array(series[settings.plot_key]).copy()
    qe = payload.get("engine") == "qe"
    x = np.arange(1, len(y) + 1, dtype=float) if qe else _array(series.get("step")).copy()
    metadata = payload.get("metadata") or {}
    phases = _array(series.get("phase_index")) if not qe else np.array([], dtype=float)
    phase_names = [str(name) for name in metadata.get("phases", [])]
    notes = ["Only parsed records are plotted; no smoothing, interpolation, fitting, or invented samples.",
             "Solver termination status is not proof of parameter convergence or model validity."]
    if _RAW_TO_CANONICAL.get(settings.plot_key, settings.plot_key) == "max_force_component_ev_a":
        notes.append("LAMMPS Fmax is the maximum absolute force component, not an atomic force-vector norm.")
    points_only = False
    if qe:
        notes.append("The x axis is a parsed record index, not a global SCF iteration or ionic step; cycle boundaries and unparsed log lines are unavailable.")
        if settings.plot_key == "scf_error_ry":
            notes.append("QE estimated SCF accuracy is an energy-error upper-bound estimate, not a residual-vector norm.")
        if any("非有限" in str(warning) and "跳过" in str(warning) for warning in payload.get("warnings", [])):
            points_only = True
            notes.append("The QE parser discarded nonfinite quantities; points only because original gap positions are unavailable.")
    elif len(phases) and len(phases) != len(y):
        notes.append("Phase records cannot be aligned; points only, without connecting potentially unrelated stages.")
        points_only = True
    if not qe and metadata.get("nonfinite_thermo"):
        points_only = True
        notes.append("The parser discarded invalid thermo rows; points only because their original gap positions are unavailable.")
    if descriptor.unit_trust != "verified":
        notes.append("Physical units are unverified. Raw numerical values are retained without physical-unit conversion.")
    if len(phases) != len(y):
        phases = np.full(len(y), -1.0)
    phase_valid = np.isfinite(phases) & (phases == np.floor(phases)) & (phases >= -1)
    if not qe and (not phase_valid.all() or (phases < 0).any()):
        points_only = True
        notes.append("One or more thermo records have no verified phase identity; points only to avoid joining unidentified stages.")
    finite = np.isfinite(x) & np.isfinite(y)
    positive = finite & (y > 0)
    if settings.y_scale == "log" and not positive.any():
        raise ValueError("对数纵轴至少需要一个大于0的有限数据点；请改用线性纵轴")
    scale = settings.y_scale
    if scale == "auto":
        scale = "log" if settings.plot_key == "scf_error_ry" and finite.any() and (y[finite] > 0).all() else "linear"
    valid = positive if scale == "log" else finite
    if scale == "log" and np.any(finite & (y <= 0)):
        notes.append("Nonpositive records are excluded from the log-scale display, remain in CSV, and interrupt lines.")
    exclusions = ["" if valid[index] else "nonfinite_or_missing" if not finite[index] else "nonpositive_on_log_axis"
                  for index in range(len(y))]
    groups: list[list[int]] = []
    for index in np.flatnonzero(valid).tolist():
        previous = index - 1
        new_segment = (not groups or previous != groups[-1][-1] or points_only
                       or not phase_valid[index] or not phase_valid[previous]
                       or phases[index] != phases[previous]
                       or (not qe and x[index] <= x[previous]))
        if new_segment:
            groups.append([])
        groups[-1].append(index)
    segment_ids: list[int | None] = [None] * len(y)
    for number, group in enumerate(groups, 1):
        for index in group:
            segment_ids[index] = number
    if not qe:
        notes.append("Lines stop at phase changes, non-increasing engine steps, nonfinite/missing coordinates, and unavailable phase boundaries.")
        notes.append("LAMMPS curves retain reported thermo values; total versus per-atom normalization is not independently established by the current parser.")
    if settings.x_label or settings.y_label:
        notes.append("Axis text was manually overridden; default scientific labels and units remain in this metadata.")
    return _PlotData(descriptor, x, y, phases, phase_names, [np.asarray(group) for group in groups],
                     segment_ids, exclusions, notes, scale, points_only, payload)


def _phase_name(data: _PlotData, index: int, language: str) -> str:
    phase = data.phases[index]
    if not math.isfinite(phase) or phase != int(phase) or phase < 0:
        return "未标记阶段" if language == "zh" else "Unlabelled stage"
    number = int(phase)
    if number < len(data.phase_names):
        name = data.phase_names[number]
        return _PHASE_ZH.get(name.lower(), name) if language == "zh" else name.upper() if name.lower() in {"nvt", "nve", "npt"} else name.capitalize()
    return f"阶段{number + 1}" if language == "zh" else f"Stage {number + 1}"


def _build(data: _PlotData, settings: PlotSettings) -> Figure:
    # Set all visible styles explicitly: no global theme or rcParams mutation.
    figure = Figure(figsize=(settings.width_mm / 25.4, settings.height_mm / 25.4),
                    dpi=settings.dpi, facecolor="white", layout="constrained")
    figure.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.02, hspace=0.02)
    axis = figure.add_subplot(111, facecolor="white")
    family = ["Microsoft YaHei", "DejaVu Sans"] if settings.language == "zh" else ["Arial", "DejaVu Sans"]
    for spine in axis.spines.values():
        spine.set_color("#202020")
        spine.set_linewidth(0.7)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", which="both", direction="out", width=0.7, length=3,
                     colors="#202020", labelsize=settings.font_size)
    axis.tick_params(which="minor", length=1.8)
    colors = _PALETTES[settings.palette]
    phase_order: dict[str, int] = {}
    seen = set()
    segments = data.segments
    if data.points_only:
        # Discarded-row positions are unknown. Batch the separate points by
        # phase instead of allocating one Matplotlib artist per thermo row.
        points_by_phase: dict[str, list[int]] = {}
        for segment in segments:
            key = str(data.phases[int(segment[0])])
            points_by_phase.setdefault(key, []).extend(segment.tolist())
        segments = [np.asarray(indices) for indices in points_by_phase.values()]
    for segment in segments:
        first = int(segment[0])
        phase_key = str(data.phases[first])
        phase_number = phase_order.setdefault(phase_key, len(phase_order))
        phase_name = _phase_name(data, first, settings.language)
        # A singleton always needs a marker, even if the user hides markers.
        marker = ("o", "s", "^", "D")[phase_number % 4] if settings.show_markers or len(segment) == 1 or data.points_only else None
        style = ("-", "--", "-.", ":")[phase_number % 4]
        label = phase_name if phase_key not in seen else "_nolegend_"
        axis.plot(data.x[segment], data.y[segment], color=colors[phase_number % len(colors)],
                  linewidth=settings.line_width, linestyle="None" if data.points_only else style,
                  marker=marker, markersize=max(2.2, settings.font_size * 0.34),
                  markeredgewidth=0.65, markerfacecolor="white", label=label)
        seen.add(phase_key)
    axis.set_yscale(data.y_scale)
    xlabel = data.descriptor.x_label_zh if settings.language == "zh" else data.descriptor.x_label
    ylabel = data.descriptor.y_label_zh if settings.language == "zh" else data.descriptor.y_label
    axis.set_xlabel(settings.x_label or xlabel, fontsize=settings.font_size, color="#202020", fontfamily=family)
    axis.set_ylabel(settings.y_label or ylabel, fontsize=settings.font_size, color="#202020", fontfamily=family)
    if settings.title:
        axis.set_title(settings.title, fontsize=settings.font_size + 1, color="#202020", fontfamily=family, pad=7)
    if settings.show_grid:
        axis.grid(True, which="major", color="#d7dce1", linewidth=0.45, alpha=0.8)
        axis.set_axisbelow(True)
    else:
        axis.grid(False, which="both")
    axis.margins(x=0.04, y=0.08)
    if data.payload.get("engine") == "lammps" and any(math.isfinite(value) and value >= 0 for value in data.phases):
        legend = axis.legend(frameon=False, fontsize=max(6, settings.font_size - 1), loc="best",
                             handlelength=2.2, labelspacing=0.4)
        for label in legend.get_texts():
            label.set_fontfamily(family)
    for label in (*axis.get_xticklabels(), *axis.get_yticklabels(), axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text()):
        label.set_fontfamily(family)
        label.set_fontsize(settings.font_size)
    # Exposed as read-only documentation for preview/export consumers.
    figure.matwork_plot_info = {"descriptor": asdict(data.descriptor), "notes": list(data.notes),
                               "y_scale": data.y_scale, "points_only": data.points_only,
                               "scientific_status": data.payload.get("scientific_status", "not_checked")}
    return figure


def build_plot(result: ParsedResult | Mapping[str, Any], settings: PlotSettings) -> Figure:
    """Create a white-background Figure; callers choose a Qt or Agg canvas."""
    with _RENDER_LOCK:
        return _build(_prepare(result, settings), settings)


def render_preview_png(result: ParsedResult | Mapping[str, Any], settings: PlotSettings, *,
                       dpi: int = 120, cancel_event: threading.Event | None = None,
                       include_info: bool = False) -> bytes | tuple[bytes, dict]:
    """Render a worker-safe PNG preview under the same lock as file exports."""
    if isinstance(dpi, bool) or not isinstance(dpi, int) or not 60 <= dpi <= 600:
        raise ValueError("预览分辨率必须在60—600dpi内")
    _check_cancel(cancel_event)
    with _RENDER_LOCK:
        _check_cancel(cancel_event)
        figure = _build(_prepare(result, settings), settings)
        try:
            stream = io.BytesIO()
            figure.savefig(stream, format="png", dpi=dpi, facecolor="white", edgecolor="white", transparent=False)
            _check_cancel(cancel_event)
            content = stream.getvalue()
            return (content, figure.matwork_plot_info) if include_info else content
        finally:
            figure.clear()


def _finite_json(value: Any) -> Any:
    if isinstance(value, (np.floating, float)) and not math.isfinite(value):
        return {"nonfinite": "NaN" if math.isnan(value) else "+Infinity" if value > 0 else "-Infinity"}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Mapping):
        return {str(key): _finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_finite_json(item) for item in value]
    return value


def _number_csv(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Infinity" if value > 0 else "-Infinity"
    return repr(float(value))


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("已取消导出")


def _commit_files(staged: list[Path], destinations: tuple[Path, ...], temporary: Path) -> None:
    """Commit a three-file set, restoring old files on an ordinary I/O failure.

    Each replacement is atomic on the local filesystem. A process/power crash
    during the multi-file commit cannot be made transactional without a journal.
    CSV and JSON are committed first; the main image is the last commit marker.
    """
    backups: dict[Path, Path] = {}
    written: list[Path] = []
    order = (1, 2, 0)
    try:
        for index in order:
            target = destinations[index]
            if target.exists():
                backup = temporary / (str(index) + ".previous")
                os.replace(target, backup)
                backups[target] = backup
            os.replace(staged[index], target)
            written.append(target)
    except OSError as error:
        rollback_errors = []
        for target in reversed(written):
            try:
                target.unlink(missing_ok=True)
            except OSError as restore_error:
                rollback_errors.append(str(restore_error))
        for target, backup in backups.items():
            try:
                os.replace(backup, target)
            except OSError as restore_error:
                rollback_errors.append(str(restore_error))
        if rollback_errors:
            # Do not remove old files if the filesystem also refuses rollback.
            raise OSError(f"导出失败且恢复旧文件受阻；请保留恢复目录{temporary}：" + "; ".join(rollback_errors)) from error
        raise


def export_plot(result: ParsedResult | Mapping[str, Any], settings: PlotSettings, path: str | Path, *,
                context: Mapping[str, Any] | None = None,
                cancel_event: threading.Event | None = None) -> ExportedPlot:
    """Export PNG/PDF/SVG, exact plotted records, and a reproducibility manifest.

    The UI owns overwrite consent. No partial rendering can overwrite an existing
    image. Cancellation is honoured until the short atomic replacement stage.
    """
    target = Path(path).expanduser().absolute()
    extension = target.suffix.lower()
    if extension not in {".png", ".pdf", ".svg"}:
        raise ValueError("科研绘图导出支持PNG、PDF和SVG格式")
    if not target.parent.is_dir():
        raise ValueError("请选择已存在的导出目录")
    outputs = ExportedPlot(target, target.with_suffix(".csv"), target.with_suffix(".plot.json"))
    if any(item.exists() and not item.is_file() for item in outputs.paths):
        raise ValueError("导出目标被文件夹占用，请更换文件名")
    _check_cancel(cancel_event)
    data = _prepare(result, settings)
    provenance = {}
    # Never copy arbitrary UI context or input attachments into an export.
    for key in ("run_id", "source_id", "project_id", "structure_id"):
        value = (context or {}).get(key)
        if value is not None:
            provenance[key] = str(value)[:512]
    provenance.setdefault("run_id", None)
    provenance.setdefault("source_id", None)
    staged_directory = Path(tempfile.mkdtemp(prefix=".matwork-plot-", dir=target.parent))
    cleanup = True
    try:
        staged = [staged_directory / item.name for item in outputs.paths]
        with _RENDER_LOCK:
            _check_cancel(cancel_event)
            figure = _build(data, settings)
            try:
                # SVG text remains editable. PDF embeds TrueType fonts; other
                # visual styles are set explicitly and never mutate rcParams.
                with rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
                    figure.savefig(staged[0], format=extension[1:], dpi=settings.dpi,
                                   facecolor="white", edgecolor="white", transparent=False)
            finally:
                figure.clear()
        _check_cancel(cancel_event)
        with staged[1].open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("record_index", "x", "y", "phase_index", "phase_name", "segment_id", "plotted", "exclusion"))
            for index, (x, y) in enumerate(zip(data.x, data.y)):
                writer.writerow((index + 1, _number_csv(x), _number_csv(y),
                                 _number_csv(data.phases[index]) if data.payload.get("engine") == "lammps" else "",
                                 _phase_name(data, index, "en") if data.payload.get("engine") == "lammps" else "",
                                 data.segment_ids[index] or "", not bool(data.exclusions[index]), data.exclusions[index]))
        _check_cancel(cancel_event)
        selected_source = {"engine": data.payload.get("engine"), "key": settings.plot_key,
                           "x": data.x.tolist(), "y": data.y.tolist(), "phase_index": data.phases.tolist(),
                           "phases": data.phase_names, "unit_trust": data.descriptor.unit_trust}
        source_json = json.dumps(_finite_json(selected_source), ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
        manifest = {
            "schema_version": "1.0", "generator": "MatWorkbench scientific plotting",
            "software": {"matworkbench": matwork_version, "matplotlib": matplotlib_version, "numpy": np.__version__},
            "settings": settings.model_dump(mode="json"), "descriptor": asdict(data.descriptor),
            "label_overrides": {key: getattr(settings, key) for key in ("x_label", "y_label") if getattr(settings, key)},
            "source": {**provenance, "engine": data.payload.get("engine"),
                       "selected_records_sha256": hashlib.sha256(source_json).hexdigest(),
                       "hash_scope": "selected parsed coordinates, phases, metric key and unit trust; not the original engine log",
                       "scientific_status": data.payload.get("scientific_status", "not_checked"),
                       "execution_complete": data.payload.get("execution_complete", False),
                       "unit_trust": data.descriptor.unit_trust,
                       "unit_evidence": {"basis": "QE parser unit-qualified quantities" if data.payload.get("engine") == "qe" else "canonical metal-unit parser quantity" if data.descriptor.unit_trust == "verified" else "raw quantity or missing metal-unit evidence; no physical-unit assumption",
                                         "final_log_unit_style": (data.payload.get("metadata") or {}).get("unit_style")},
                       "warnings": [str(item) for item in data.payload.get("warnings", [])]},
            "data": {"csv": outputs.csv.name, "rows": len(data.y),
                     "displayed_points": sum(len(segment) for segment in data.segments),
                     "segments": len(data.segments), "y_scale": data.y_scale, "phase_names": data.phase_names,
                     "points_only": data.points_only, "csv_numbers": "exact Python float representations; nonfinite values explicitly tagged; excluded records retained",
                     "csv_sha256": hashlib.sha256(staged[1].read_bytes()).hexdigest()},
            "image": {"file": target.name, "format": extension[1:],
                      "width_mm": settings.width_mm, "height_mm": settings.height_mm,
                      "dpi": settings.dpi if extension == ".png" else None,
                      "sha256": hashlib.sha256(staged[0].read_bytes()).hexdigest(),
                      "svg_text_editable": extension == ".svg",
                      "font_families": ["Microsoft YaHei", "DejaVu Sans"] if settings.language == "zh" else ["Arial", "DejaVu Sans"],
                      "svg_fonts_embedded": False if extension == ".svg" else None,
                      "svg_font_notice": "Editable SVG text uses fonts installed on the receiving system; PDF embeds TrueType fonts." if extension == ".svg" else None},
            "notes": data.notes,
            "reproduction": "Use CSV x/y records in order, split by segment_id, and apply settings. Empty segment_id means an excluded row; never reconnect across it. No data have been smoothed or fitted.",
        }
        staged[2].write_text(json.dumps(_finite_json(manifest), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        _check_cancel(cancel_event)
        with _EXPORT_LOCK:
            _check_cancel(cancel_event)
            try:
                _commit_files(staged, outputs.paths, staged_directory)
            except OSError:
                cleanup = not any(staged_directory.glob("*.previous"))
                raise
        return outputs
    finally:
        if cleanup:
            # This directory was created by mkdtemp directly under the selected
            # export parent and contains only this transaction's own files.
            for item in staged_directory.iterdir():
                item.unlink(missing_ok=True)
            staged_directory.rmdir()
