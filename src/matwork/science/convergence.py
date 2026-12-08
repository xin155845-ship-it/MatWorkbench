"""Energy convergence criteria for actual, comparable, fixed-geometry SCF runs.

No synthetic energies. Success means two adjacent differences met the chosen
tolerance, not proof of all properties, no Pulay stress, or a global error bound.
QE parameter units: https://www.quantum-espresso.org/Doc/INPUT_PW.html .
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from matwork.models import QESettings, Structure

Variable = Literal["ecutwfc_ry", "ecutrho_ry", "kpoints"]
PointValue = float | list[Annotated[int, Field(ge=1, le=256)]]


class ConvergencePoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)
    value: PointValue
    energy_ev: float
    atom_count: int = Field(ge=1)
    scf_converged: bool
    execution_complete: bool
    structure_id: str = Field(min_length=1)
    settings_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    job_id: str = Field(min_length=1)


class ConvergenceAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)
    converged: bool
    selected_value: PointValue | None
    deltas_ev_atom: list[float]
    reason: str
    warnings: list[str] = Field(default_factory=list)


def convergence_fingerprint(settings: QESettings, structure: Structure, variable: Variable = "ecutwfc_ry") -> str:
    if variable not in {"ecutwfc_ry", "ecutrho_ry", "kpoints"}:
        raise ValueError("未知收敛变量")
    parameters = settings.model_dump()
    parameters.pop(variable)
    if variable == "ecutwfc_ry":
        # A cutoff sweep preserves the initial charge/wavefunction ratio, so
        # both cutoffs change together and the ratio must remain comparable.
        parameters.pop("ecutrho_ry")
        parameters["rho_wfc_ratio"] = round(settings.ecutrho_ry / settings.ecutwfc_ry, 12)
    document = {"variable": variable, "structure": structure.model_dump(), "fixed_parameters": parameters}
    return hashlib.sha256(json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def settings_for_point(settings: QESettings, variable: Variable, value: PointValue) -> QESettings:
    data = settings.model_dump()
    data["calculation"] = "scf"
    if variable == "kpoints":
        if not isinstance(value, list) or len(value) != 3 or any(type(v) is not int for v in value):
            raise ValueError("k网格扫描点须为三个整数")
        data["kpoints"] = tuple(value)
    elif variable in {"ecutwfc_ry", "ecutrho_ry"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("截断能扫描点须为有限正数（Ry）")
        data[variable] = value
        if variable == "ecutwfc_ry":
            data["ecutrho_ry"] = float(value) * settings.ecutrho_ry / settings.ecutwfc_ry
    else:
        raise ValueError("未知收敛变量")
    result = QESettings.model_validate(data)
    if result.ecutrho_ry < result.ecutwfc_ry:
        raise ValueError("扫描点电荷密度截断低于波函数截断")
    return result


def validate_values(values: list[PointValue], variable: Variable) -> None:
    if not 3 <= len(values) <= 8:
        raise ValueError("收敛扫描必须有3—8个递增测试点")
    previous = None
    for value in values:
        if variable == "kpoints":
            if (not isinstance(value, list) or len(value) != 3
                    or any(type(v) is not int or not 1 <= v <= 256 for v in value)):
                raise ValueError("k网格扫描点须为三个1—256内整数")
            if previous is not None and (value == previous or any(x < y for x, y in zip(value, previous))):
                raise ValueError("k网格每个方向不能变稀，连续网格必须不同")
        else:
            if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                    or previous is not None and value <= previous):
                raise ValueError("截断能测试点必须为有限正数且严格递增")
        previous = value


def assess_convergence(points: list[ConvergencePoint | dict], energy_tolerance_ev_atom: float, *,
                       variable: Variable = "ecutwfc_ry") -> ConvergenceAssessment:
    if (type(energy_tolerance_ev_atom) not in (float, int) or not math.isfinite(energy_tolerance_ev_atom)
            or not 0 < energy_tolerance_ev_atom <= 1):
        raise ValueError("每原子能量阈值须为0—1eV/atom内有限正数")
    values = [ConvergencePoint.model_validate(p) for p in points]
    warnings = ["两次相邻能量差阈值仅适用于本结构和本扫描；不能证明力、应力、能带、吸附能或所有物性收敛。",
                "建议用更高参数确认并单独收敛其他变量；截断能扫描保持初始ecutrho/ecutwfc比例。"]
    def outcome(reason, *, passed=False, selected=None, deltas=None):
        return ConvergenceAssessment(converged=passed, selected_value=selected, deltas_ev_atom=deltas or [],
                                     reason=reason, warnings=warnings)
    if not values:
        return outcome("尚无实际完成的SCF测试点")
    first = values[0]
    if any(not p.execution_complete or not p.scf_converged for p in values):
        return outcome("存在未完整执行或SCF未收敛测试点，不能判定能量收敛")
    if any((p.atom_count, p.structure_id, p.settings_fingerprint) !=
           (first.atom_count, first.structure_id, first.settings_fingerprint) for p in values):
        return outcome("结构、原子数或固定参数指纹不一致，测试点不可比较")
    if len({p.job_id for p in values}) != len(values):
        return outcome("同一实际任务不能冒充多个独立扫描点")
    try:
        # validate_values has a 3-point minimum; pad no data, simply check order
        # after at least three real results are available.
        if len(values) >= 3:
            validate_values([p.value for p in values], variable)
    except ValueError as exc:
        return outcome(str(exc))
    deltas = [abs(b.energy_ev - a.energy_ev) / a.atom_count for a, b in zip(values, values[1:])]
    if len(values) < 3:
        return outcome("至少需要三个真实测试点，检查连续两次每原子能量差", deltas=deltas)
    # Only the latest window is actionable; later failed criteria invalidate an
    # earlier apparent plateau rather than selecting a known unstable result.
    if deltas[-1] < energy_tolerance_ev_atom and deltas[-2] < energy_tolerance_ev_atom:
        return outcome("连续两次相邻能量差/原子小于预设阈值；建议采用最新测试参数并做确认点",
                       passed=True, selected=values[-1].value, deltas=deltas)
    return outcome("连续两次能量差条件尚未满足；不能放宽目标阈值或声称已收敛", deltas=deltas)
