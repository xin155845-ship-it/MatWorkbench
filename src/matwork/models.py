"""Versioned contracts shared by the desktop, API and engine adapters."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def new_id() -> str:
    return str(uuid4())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Site(Model):
    atom_id: str = Field(default_factory=new_id)
    symbol: str
    species_label: str | None = Field(default=None, max_length=3)
    position: tuple[float, float, float]
    fixed: tuple[bool, bool, bool] = (False, False, False)

    @field_validator("symbol")
    @classmethod
    def valid_symbol(cls, value: str) -> str:
        from ase.data import atomic_numbers
        if value not in atomic_numbers or value == "X":
            raise ValueError(f"未知元素：{value}")
        return value

    @model_validator(mode="after")
    def valid_species_label(self):
        from ase.data import atomic_numbers
        if self.species_label is not None and (
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,2}", self.species_label)
            or not self.species_label.startswith(self.symbol)
            or (self.species_label in atomic_numbers and self.species_label != self.symbol)
        ):
            raise ValueError("物种标签须以真实元素符号开头，最多3个字母、数字或下划线")
        return self


class Structure(Model):
    schema_version: Literal["1.0"] = "1.0"
    id: str = Field(default_factory=new_id)
    name: str = "未命名结构"
    parent_id: str | None = None
    cell: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    pbc: tuple[bool, bool, bool] = (True, True, True)
    sites: list[Site] = Field(min_length=1, max_length=100000)
    length_unit: Literal["angstrom"] = "angstrom"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_cell_ids(self) -> "Structure":
        ids = [site.atom_id for site in self.sites]
        if len(set(ids)) != len(ids):
            raise ValueError("atom_id必须唯一")
        matrix = np.asarray(self.cell, dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("晶胞数值必须有限")
        for axis, periodic in enumerate(self.pbc):
            if periodic and np.linalg.norm(matrix[axis]) < 1e-8:
                raise ValueError("周期方向必须有非零晶胞矢量")
        if all(self.pbc) and abs(np.linalg.det(matrix)) < 1e-8:
            raise ValueError("三维周期晶胞体积必须非零")
        return self


class Check(Model):
    code: str
    level: Literal["error", "warning", "info"]
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationReport(Model):
    checks: list[Check] = Field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not any(check.level == "error" for check in self.checks)


class QESettings(Model):
    calculation: Literal["scf", "relax", "vc-relax", "bands", "nscf"] = "scf"
    ecutwfc_ry: float = Field(default=40, gt=0, le=2000)
    ecutrho_ry: float = Field(default=320, gt=0, le=20000)
    kpoints: tuple[int, int, int] = (4, 4, 4)
    koffset: tuple[int, int, int] = (0, 0, 0)
    conv_thr_ry: float = Field(default=1e-8, gt=0, le=1)
    mixing_beta: float = Field(default=0.3, gt=0, le=1)
    electron_maxstep: int = Field(default=100, ge=1, le=10000)
    pseudopotentials: dict[str, str] = Field(default_factory=dict)
    pseudo_dir: str = "./pseudo"
    occupations: Literal["fixed", "smearing"] = "fixed"
    smearing: Literal["gaussian", "mp", "mv", "fd"] = "mv"
    degauss_ry: float = Field(default=0.01, gt=0)
    total_charge: float = 0
    spin_polarized: bool = False
    starting_magnetization: dict[str, float] = Field(default_factory=dict)
    total_magnetization: float | None = Field(default=None, ge=0, le=10000)
    functional: str = "PBE"
    force_threshold_ev_a: float = Field(default=0.01, gt=0,
        description="QE ionic force-component threshold in eV/angstrom; the reported maximum force vector norm is a separate quantity")
    dipole_correction: bool = False
    dipole_axis: Literal[1, 2, 3] = 3
    dipole_position: float = Field(default=0.9, gt=0, lt=1)
    dipole_width: float = Field(default=0.05, gt=0, lt=0.5)

    @field_validator("kpoints")
    @classmethod
    def positive_mesh(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if any(not 1 <= x <= 256 for x in value):
            raise ValueError("k点网格必须在1—256内")
        return value

    @field_validator("koffset")
    @classmethod
    def valid_offset(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if any(x not in (0, 1) for x in value):
            raise ValueError("k点偏移只能为0或1")
        return value

    @field_validator("starting_magnetization")
    @classmethod
    def valid_magnetization(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not -1 <= moment <= 1 for moment in value.values()):
            raise ValueError("初始磁化按价电子比例定义，必须在−1至1内")
        return value


class MDSettings(Model):
    mode: Literal["minimize", "nve", "nvt", "nvt_nve", "npt"] = "nvt_nve"
    potential_file: str = "Si.sw"
    temperature_k: float = Field(default=300, gt=0, le=10000)
    timestep_fs: float = Field(default=1, gt=0, le=10)
    equilibration_steps: int = Field(default=2000, ge=0, le=100000000)
    production_steps: int = Field(default=2000, ge=1, le=100000000)
    seed: int = Field(default=4928459, ge=1, le=900000000)
    dump_every: int = Field(default=100, ge=1)
    pressure_bar: float = 0


class Resources(Model):
    mpi_ranks: int = Field(default=4, ge=1, le=12)
    omp_threads: int = Field(default=1, ge=1, le=12)
    estimated_memory_gb: float = Field(default=8, gt=0, le=28)
    max_attempt_seconds: int = Field(default=14400, ge=5, le=86400)

    @model_validator(mode="after")
    def cpu_budget(self) -> "Resources":
        if self.mpi_ranks * self.omp_threads > 12:
            raise ValueError("首版本机策略最多使用12个逻辑处理器")
        return self


class WorkflowRequest(Model):
    submission_id: str = Field(default_factory=new_id, min_length=8, max_length=128)
    project_id: str
    structure_id: str
    engine: Literal["qe", "lammps"] = "qe"
    qe: QESettings = Field(default_factory=QESettings)
    md: MDSettings = Field(default_factory=MDSettings)
    resources: Resources = Field(default_factory=Resources)


class InputBundle(Model):
    engine: str
    files: dict[str, str]
    checks: list[Check] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedResult(Model):
    engine: str
    execution_complete: bool = False
    scientific_status: Literal["not_checked", "passed", "warning", "failed"] = "not_checked"
    energy_ev: float | None = None
    max_force_ev_a: float | None = None
    scf_converged: bool | None = None
    ionic_converged: bool | None = None
    series: dict[str, list[float]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
