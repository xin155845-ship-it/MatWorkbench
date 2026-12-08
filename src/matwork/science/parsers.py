"""Conservative text parsers: missing quantities remain None, never zero."""
from __future__ import annotations

import re

import numpy as np
from ase.data import atomic_numbers
from ase.units import Bohr, Rydberg

from matwork.models import ParsedResult

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"


def _float(value: str) -> float:
    number = float(value.replace("D", "E").replace("d", "e"))
    if not np.isfinite(number):
        raise ValueError("非有限数值")
    return number


def _qe_last_structure(text: str, nat: int | None, warnings: list[str]) -> dict | None:
    """Read only explicit PW text coordinate cards; never invent missing units."""
    if not nat:
        return None
    alat_match = re.search(r"lattice parameter\s*\(alat\)\s*=\s*(" + _NUMBER + r")\s+a\.u\.", text, re.I)
    alat = _float(alat_match.group(1)) * Bohr if alat_match else None

    def scale_for(unit: str) -> float | None:
        unit = unit.strip().lower()
        if unit == "angstrom":
            return 1.0
        if unit == "bohr":
            return Bohr
        if unit.startswith("alat"):
            explicit = re.search(r"alat\s*=\s*(" + _NUMBER + ")", unit)
            return _float(explicit.group(1)) * Bohr if explicit else alat
        return None

    def card_units(match):
        return next((part for part in match.groups() if part is not None), "")

    def cards(name):
        return list(re.finditer(r"(?mi)^\s*" + name + r"\s*(?:\(([^)]*)\)|\{([^}]*)\}|([A-Za-z]+))\s*$", text))

    cell_candidates = []
    if alat is not None:
        axis_rows = re.findall(r"a\(\s*([123])\)\s*=\s*\(\s*(" + _NUMBER + r")\s+(" + _NUMBER + r")\s+(" + _NUMBER + r")\s*\)", text, re.I)
        if len(axis_rows) >= 3 and {row[0] for row in axis_rows[:3]} == {"1", "2", "3"}:
            initial_cell = np.asarray([[_float(v) for v in row[1:]] for row in sorted(axis_rows[:3])]) * alat
            cell_candidates.append((-1, initial_cell))
    for card in cards("CELL_PARAMETERS"):
        scale = scale_for(card_units(card))
        rows = text[card.end():].strip().splitlines()[:3]
        if scale is None or len(rows) != 3:
            continue
        try:
            cell = np.asarray([[_float(v) for v in row.split()] for row in rows]) * scale
            if cell.shape == (3, 3) and np.isfinite(cell).all() and abs(np.linalg.det(cell)) > 1e-8:
                cell_candidates.append((card.start(), cell))
        except (ValueError, TypeError):
            continue
    position_cards = cards("ATOMIC_POSITIONS")
    if not position_cards:
        return None
    card = position_cards[-1]
    unit = card_units(card).strip().lower()
    rows = text[card.end():].strip().splitlines()[:nat]
    symbols, positions = [], []
    pattern = r"^\s*([A-Z][A-Za-z0-9_]*)\s+(" + _NUMBER + r")\s+(" + _NUMBER + r")\s+(" + _NUMBER + r")(?:\s|$)"
    try:
        for row in rows:
            match = re.match(pattern, row)
            if not match:
                break
            symbols.append(match.group(1))
            positions.append([_float(value) for value in match.groups()[1:]])
        if len(positions) != nat:
            warnings.append("最后原子坐标卡不完整，未用较早坐标冒充最终结构")
            return None
        applicable = [cell for at, cell in cell_candidates if at < card.start()]
        cell = applicable[-1] if applicable else None
        if unit == "crystal":
            if cell is None:
                warnings.append("最后分数坐标缺少可核实晶胞，未猜测笛卡尔坐标")
                return None
            cartesian = np.asarray(positions) @ cell
        else:
            scale = scale_for(unit)
            if scale is None:
                warnings.append("最后原子坐标卡单位不受支持或缺失，未作单位推断")
                return None
            cartesian = np.asarray(positions) * scale
        if not np.isfinite(cartesian).all():
            return None
        labels = symbols
        symbols = []
        for label in labels:
            if label in atomic_numbers:
                symbols.append(label)
            else:
                element = next((label[:size] for size in (2, 1) if label[:size] in atomic_numbers), None)
                if element is None:
                    warnings.append("最后坐标包含未知元素标签，未生成结构")
                    return None
                symbols.append(element)
        return {"symbols": symbols, "species_labels": labels, "positions_angstrom": cartesian.tolist(),
                "cell_angstrom": cell.tolist() if cell is not None else None,
                "source": "last_printed_explicit_pw_coordinate_card",
                "source_coordinate_unit": unit, "geometry_validated": False}
    except (ValueError, TypeError):
        warnings.append("最后坐标卡包含无法解释的数值，未生成结果结构")
        return None


def annotate_mobile_forces(result: ParsedResult, fixed_components: list[list[bool]]) -> None:
    """Keep total forces and separately measure unconstrained Cartesian forces.

    Constraint masks must come from the immutable input, never guessed from
    small output forces. Missing or incompatible evidence produces no number.
    This does not override the engine's own termination criteria.
    """
    values = result.metadata.get("forces_ev_a")
    if values is None:
        return
    forces = np.asarray(values, dtype=float)
    masks = np.asarray(fixed_components)
    if (forces.ndim != 2 or forces.shape[1:] != (3,) or masks.shape != forces.shape
            or masks.dtype != np.dtype(bool) or not np.isfinite(forces).all()):
        result.warnings.append("固定约束与最终受力证据不兼容，未生成可动自由度最大受力")
        return
    mobile = np.where(masks, 0.0, forces)
    result.metadata["max_mobile_force_ev_a"] = float(np.linalg.norm(mobile, axis=1).max())
    result.metadata["max_mobile_force_component_ev_a"] = float(np.abs(mobile).max())
    result.metadata["mobile_force_definition"] = "maximum_atomic_vector_norm_after_zeroing_input_fixed_cartesian_components"
    result.metadata["mobile_force_constraint_source"] = "immutable_input_bundle"


def parse_qe(text: str, calculation: str | None = None) -> ParsedResult:
    """Parse one PWSCF execution, optionally with its immutable input context.

    ``passed`` only covers identifiable solver termination. It never asserts
    cutoff/k-point convergence or that a relaxed structure is a global minimum.
    """
    starts = list(re.finditer(r"(?m)^\s*Program PWSCF\b", text))
    if starts:
        text = text[starts[-1].start():]
    result = ParsedResult(engine="qe")
    result.execution_complete = bool(re.search(r"(?m)^\s*JOB DONE\.\s*$", text))
    fatal = bool(re.search(r"Error in routine|MPI_ABORT|Segmentation fault", text, re.I))
    events = list(re.finditer(r"convergence\s+(has been achieved|NOT achieved)", text, re.I))
    if events:
        result.scf_converged = "not" not in events[-1].group(1).lower()
        cycle_starts = list(re.finditer(r"(?mi)^\s*Self-consistent Calculation\s*$", text))
        if cycle_starts and cycle_starts[-1].start() > events[-1].start():
            result.scf_converged = None
            result.warnings.append("最后电子迭代尚无终止证据；较早SCF收敛不能代表最后离子步")
    def quantities(pattern, scale=1):
        values = []
        for value in re.findall(pattern, text, re.I):
            try:
                converted = _float(value) * scale
                if not np.isfinite(converted):
                    raise ValueError("单位转换后非有限数值")
                values.append(converted)
            except ValueError:
                result.warnings.append("日志包含无法解释的非有限数值，已跳过对应量")
        return values
    energies = quantities(r"!\s+total energy\s*=\s*(" + _NUMBER + r")\s+Ry", Rydberg)
    errors = quantities(r"estimated scf accuracy\s*<\s*(" + _NUMBER + r")\s+Ry")
    result.series = {"energy_ev": energies, "scf_error_ry": errors}
    if energies:
        result.energy_ev = energies[-1]
    ionic_successes = list(re.finditer(r"bfgs converged in", text, re.I))
    ionic_failures = list(re.finditer(r"maximum number of steps has been reached|bfgs failed", text, re.I))
    ionic_started = calculation in {"relax", "vc-relax"} or bool(re.search(
        r"BFGS Geometry Optimization|number of bfgs steps|bfgs converged in|Entering Dynamics", text, re.I))
    if ionic_started:
        if ionic_successes and (not ionic_failures or ionic_successes[-1].start() > ionic_failures[-1].start()):
            result.ionic_converged = True
        elif ionic_failures or result.execution_complete:
            result.ionic_converged = False
        # An interrupted ionic optimization has unknown convergence, not a
        # fabricated negative result; execution evidence still blocks success.
    nat_match = re.search(r"number of atoms/cell\s*=\s*(\d+)", text, re.I)
    nat = int(nat_match.group(1)) if nat_match else None
    blocks = list(re.finditer(r"Forces acting on atoms[^\n]*", text, flags=re.I))
    force_complete = False
    if blocks:
        header = blocks[-1].group(0)
        force_text = text[blocks[-1].end():]
        rows = re.findall(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*(" + _NUMBER + r")\s+(" + _NUMBER + r")\s+(" + _NUMBER + r")", force_text, re.I)
        indices = [int(row[0]) for row in rows]
        force_complete = bool(nat and len(rows) == nat and sorted(indices) == list(range(1, nat + 1)))
        force_units = bool(re.search(r"Ry\s*/\s*(?:au|bohr)", header, re.I))
        if force_complete and force_units:
            try:
                # Reorder by engine atom index; preserve the input atom-id map.
                forces = np.array([[_float(v) for v in row[1:]] for row in sorted(rows, key=lambda row: int(row[0]))]) * (Rydberg / Bohr)
                result.max_force_ev_a = float(np.linalg.norm(forces, axis=1).max())
                result.metadata["forces_ev_a"] = forces.tolist()
            except ValueError:
                force_complete = False
                result.warnings.append("最后受力块包含非有限值，未生成最大受力")
        elif not force_units:
            result.warnings.append("最后受力块未声明Ry/au单位，未作单位推断")
        else:
            result.warnings.append("最后受力块不完整或缺原子数，未生成最大受力")
    property_only = calculation in {"bands", "nscf"} or bool(re.search(
        r"band structure calculation|non-self-consistent calculation|non self-consistent calculation", text, re.I))
    if fatal or result.scf_converged is False or result.ionic_converged is False:
        result.scientific_status = "failed"
    elif not result.execution_complete:
        result.scientific_status = "not_checked"
        result.warnings.append("未找到本次运行的JOB DONE，执行完成尚未确认")
    elif property_only:
        result.scientific_status = "warning"
        result.warnings.append("bands/nscf输出缺少已验证SCF依赖上下文，不能独立判科学通过")
    elif result.scf_converged and result.energy_ev is not None and (not ionic_started or result.ionic_converged is True):
        result.scientific_status = "passed"
        result.warnings.append("仅电子/可识别离子终止条件通过；截断能、k点、尺寸、参考态和全局基态未验证")
    else:
        result.scientific_status = "warning"
        result.warnings.append("执行结束但缺少完整电子收敛与能量证据")
    result.metadata.update({"scf_events": ["not" not in event.group(1).lower() for event in events],
                            "force_block_complete": force_complete, "atom_count": nat,
                            "energy_definition": "QE total energy", "ry_to_ev": Rydberg,
                            "force_ry_bohr_to_ev_a": Rydberg / Bohr,
                            "max_force_definition": "maximum_atomic_force_vector_norm_including_fixed_sites",
                            "calculation_context": calculation,
                            "validation_scope": "execution_and_identifiable_solver_termination_only",
                            "parameter_convergence_checked": False, "fatal_error": fatal})
    try:
        last_structure = _qe_last_structure(text, nat, result.warnings)
        if last_structure:
            last_structure["ionic_solver_converged"] = result.ionic_converged is True and result.execution_complete and not fatal
            result.metadata["last_structure"] = last_structure
    except ValueError:
        result.warnings.append("晶胞或alat含无效值，未生成结果结构")
    return result


_THERMO_COLUMNS = {"Step": "step", "Temp": "temperature_k", "PotEng": "potential_energy_ev",
                   "Pe": "potential_energy_ev", "KinEng": "kinetic_energy_ev", "TotEng": "total_energy_ev",
                   "Press": "pressure_bar", "Volume": "volume_a3", "Vol": "volume_a3", "Fmax": "max_force_component_ev_a", "c_max_force": "max_force_ev_a"}


def parse_lammps(text: str) -> ParsedResult:
    starts = list(re.finditer(r"(?m)^LAMMPS \([^\n]+\)", text))
    if starts:
        text = text[starts[-1].start():]
    result = ParsedResult(engine="lammps")
    fatal = bool(re.search(r"(?mi)^\s*(?:ERROR(?: on proc \d+)?:|MPI_ABORT|Segmentation fault)", text))
    sentinel = bool(re.search(r"(?m)^\s*MATWORK_EXECUTION_COMPLETE\s*$", text))
    result.execution_complete = not fatal and (sentinel or bool(re.search(r"(?m)^Total wall time:", text)))
    headers: list[str] | None = None
    phases: list[str] = []
    phase_index = -1
    unit_style = None
    row_units = []
    nonfinite_thermo = False
    for line in text.splitlines():
        unit_match = re.match(r"\s*units\s+(\w+)\s*$", line)
        unit_match = unit_match or re.match(r"\s*MATWORK_UNITS\s+(\w+)\s*$", line)
        if unit_match:
            unit_style = unit_match.group(1)
        phase_match = re.match(r"\s*MATWORK_PHASE\s+(\w+)\s*$", line)
        if phase_match:
            phases.append(phase_match.group(1))
            phase_index = len(phases) - 1
        tokens = line.split()
        if tokens and tokens[0] == "Step" and any(t in _THERMO_COLUMNS for t in tokens[1:]):
            headers = tokens
            continue
        if headers and len(tokens) == len(headers):
            try:
                values = [_float(v) for v in tokens]
            except ValueError:
                if tokens and (re.fullmatch(_NUMBER, tokens[0]) or tokens[0].lower() in {"nan", "inf", "-inf"}):
                    nonfinite_thermo = True
                    result.warnings.append("热力学数据含无效或非有限值，不能把较早的正常行视为有效终态")
                headers = None
                continue
            for key, value in zip(headers, values):
                canonical = _THERMO_COLUMNS.get(key)
                if canonical:
                    result.series.setdefault(canonical, []).append(value)
            result.series.setdefault("phase_index", []).append(float(phase_index))
            row_units.append(unit_style)
        elif headers:
            headers = None
    # The platform generator emits only metal units. Generic logs must explicitly
    # establish the unit style; missing units cannot be silently interpreted as eV.
    trusted_units = bool(row_units) and all(style == "metal" for style in row_units)
    potential = result.series.get("potential_energy_ev", [])
    if trusted_units and potential:
        result.energy_ev = potential[-1]
    force_max = result.series.get("max_force_ev_a", [])
    if trusted_units and force_max:
        result.max_force_ev_a = force_max[-1]
    stopping = re.findall(r"Stopping criterion\s*=\s*([^\n]+)", text, re.I)
    if stopping:
        criterion = stopping[-1].strip().lower()
        result.ionic_converged = criterion in {"force tolerance", "energy tolerance"}
    has_md = any(phase in {"nve", "nvt", "npt"} for phase in phases)
    if fatal or nonfinite_thermo or result.ionic_converged is False:
        result.scientific_status = "failed"
    elif not result.execution_complete:
        result.scientific_status = "not_checked"
        result.warnings.append("未确认LAMMPS完整结束；输入中print命令本身不算完成标记")
    elif not trusted_units:
        result.scientific_status = "warning"
        result.warnings.append("日志没有明确metal单位证据，不能将原始能量标为eV")
    elif has_md:
        result.scientific_status = "warning"
        result.warnings.append("MD执行结束；时间步、能量漂移、平衡化和有效样本量尚未验证")
    elif result.ionic_converged and result.energy_ev is not None:
        result.scientific_status = "passed"
        result.warnings.append("仅最小化终止条件通过，势函数适用域与材料精度未验证")
    else:
        result.scientific_status = "warning"
        result.warnings.append("缺少足以判定科学通过的计算类型或收敛证据")
    if not trusted_units:
        # Retain values with neutral names so unknown-unit data are not mislabeled.
        for key in list(result.series):
            if key.endswith("_ev") or key.endswith("_ev_a") or key.endswith("_bar") or key.endswith("_a3") or key.endswith("_k"):
                stem = key[:-5] if key.endswith("_ev_a") else key.rsplit("_", 1)[0]
                result.series["raw_" + stem] = result.series.pop(key)
    result.metadata.update({"unit_style": unit_style, "phases": phases, "fatal_error": fatal, "nonfinite_thermo": nonfinite_thermo,
                            "completion_sentinel": sentinel, "energy_definition": "potential energy",
                            "validation_scope": "execution_and_identifiable_minimization_termination_only",
                            "sampling_convergence_checked": False,
                            "max_force_definition": "maximum_mobile_atomic_force_vector_norm" if force_max else None})
    return result
