"""Finite, reviewable recipes: no generated Python or arbitrary ASE calls.

Coordinates come from ASE, not a language model. ``vacuum_gap_angstrom``
means the TOTAL empty gap between outermost atoms and the next slab image.
Sources: https://docs.ase-lib.org/ase/build/build.html and
https://docs.ase-lib.org/ase/build/surface.html .
"""
from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from ase.build import bulk, diamond100
from ase.constraints import FixAtoms
from ase.neighborlist import neighbor_list
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matwork.models import Structure
from matwork.science.structures import from_ase, validate_structure

Repeat = Annotated[int, Field(ge=1, le=40)]
MAX_RECIPE_ATOMS = 5000


class StructureRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)
    kind: Literal["bulk", "si001_slab"]
    material: Literal["Si", "Ge", "C", "GaAs", "SiC", "AlAs", "InP", "GaN", "AlN"]
    crystal: Literal["diamond", "zincblende", "wurtzite"]
    a_angstrom: float = Field(ge=2, le=15)
    c_angstrom: float | None = Field(default=None, ge=2, le=30)
    u: float | None = Field(default=None, gt=0, lt=0.5)
    repeat: list[Repeat] = Field(default_factory=lambda: [1, 1, 1], min_length=3, max_length=3)
    cubic: bool = True
    atomic_planes: int | None = Field(default=None, ge=4, le=100)
    vacuum_gap_angstrom: float | None = Field(default=None, ge=2, le=100)
    central_fixed_planes: int = Field(default=0, ge=0, le=99)

    @model_validator(mode="after")
    def physical_contract(self):
        expected = {"Si": "diamond", "Ge": "diamond", "C": "diamond",
                    "GaAs": "zincblende", "SiC": "zincblende", "AlAs": "zincblende",
                    "InP": "zincblende", "GaN": "wurtzite", "AlN": "wurtzite"}
        if self.crystal != expected[self.material]:
            raise ValueError("材料与晶型不匹配；支持Si/Ge/C金刚石、GaAs/SiC/AlAs/InP闪锌矿和GaN/AlN纤锌矿")
        if self.crystal == "wurtzite":
            if self.c_angstrom is None or self.u is None or self.cubic:
                raise ValueError("纤锌矿必须显式给出a、c、u，且cubic=false；不猜测晶格参数")
        elif self.c_angstrom is not None or self.u is not None:
            raise ValueError("立方晶型不接受c或u参数")
        if self.kind == "si001_slab":
            if (self.material != "Si" or self.cubic or self.atomic_planes is None
                    or self.vacuum_gap_angstrom is None or self.repeat[2] != 1):
                raise ValueError("表面仅支持Si(001)理想未重构种子；需层数、总真空间隙、cubic=false和z重复1")
            if self.central_fixed_planes >= self.atomic_planes:
                raise ValueError("中央固定平面数必须小于总平面数")
            count = self.atomic_planes * self.repeat[0] * self.repeat[1]
        else:
            if self.atomic_planes is not None or self.vacuum_gap_angstrom is not None or self.central_fixed_planes:
                raise ValueError("体相不能带表面层数、真空或固定层参数")
            count = (4 if self.crystal == "wurtzite" else 8 if self.cubic else 2) * int(np.prod(self.repeat))
        if count > MAX_RECIPE_ATOMS:
            raise ValueError(f"预览建模上限为{MAX_RECIPE_ATOMS}个原子；请降低重复次数")
        return self


def build_recipe(recipe: StructureRecipe | dict) -> Structure:
    """Build only the approved schema; always returns an UNRELAXED seed.

    A recipe can be edited before this explicit call. Building is not a run,
    structure optimisation, reconstruction search or a scientific validation.
    """
    value = StructureRecipe.model_validate(recipe)
    # Revalidate even Pydantic instances created through unsafe model_copy.
    value = StructureRecipe.model_validate(value.model_dump())
    if value.kind == "bulk":
        kwargs = {"a": value.a_angstrom, "cubic": value.cubic}
        if value.crystal == "wurtzite":
            kwargs.update(c=value.c_angstrom, u=value.u)
        atoms = bulk(value.material, value.crystal, **kwargs).repeat(value.repeat)
        name = f"{value.material} {value.crystal} {'×'.join(map(str, value.repeat))}未优化种子"
    else:
        # Cubic (100) and (001) are symmetry-equivalent; the surface normal is
        # represented by Cartesian z. ASE vacuum is PER SIDE, hence divide by 2.
        atoms = diamond100("Si", size=(value.repeat[0], value.repeat[1], value.atomic_planes),
                           a=value.a_angstrom, vacuum=value.vacuum_gap_angstrom / 2,
                           periodic=False)
        z = atoms.positions[:, 2]
        planes = np.unique(np.round(z, 8))
        if len(planes) != value.atomic_planes:
            raise ValueError("ASE表面原子平面数与配方不一致")
        first = (len(planes) - value.central_fixed_planes) // 2
        fixed_z = planes[first:first + value.central_fixed_planes]
        atoms.set_constraint(FixAtoms(indices=[i for i, h in enumerate(z)
                                              if np.any(np.isclose(h, fixed_z, atol=1e-7, rtol=0))]))
        name = f"Si(001) {value.atomic_planes}原子平面理想未优化种子"
    if not np.isfinite(atoms.positions).all() or abs(atoms.cell.volume) < 1e-8:
        raise ValueError("生成结构含无效坐标或退化晶胞")
    distances = neighbor_list("d", atoms, cutoff=5.0, self_interaction=False)
    minimum = float(distances.min()) if len(distances) else None
    if minimum is not None and minimum < 0.8:
        raise ValueError("生成结构存在小于0.8Å的异常原子距离")
    result = from_ase(atoms, name)
    result.metadata.update({"kind": "slab" if value.kind == "si001_slab" else "bulk",
        "recipe": value.model_dump(), "builder": "ASE bulk/diamond100; fixed finite recipe",
        "optimized": False, "initial_guess": True, "minimum_neighbor_distance_angstrom": minimum,
        "scientific_validation": "geometry_sanity_only_not_energy_or_stability",
        "source_urls": ["https://docs.ase-lib.org/ase/build/build.html", "https://docs.ase-lib.org/ase/build/surface.html"]})
    if value.kind == "si001_slab":
        result.metadata.update({"miller": [0, 0, 1], "reconstruction_seed": "ideal",
            "vacuum_definition": "total_cell_z_minus_outermost_atomic_extent",
            "vacuum_gap_angstrom": float(atoms.cell[2, 2] - np.ptp(atoms.positions[:, 2])),
            "atomic_planes": value.atomic_planes,
            "notice": "理想未重构Si(001)种子；表面重构、两面等价性和真空收敛均未验证"})
    report = validate_structure(result)
    if not report.valid:
        raise ValueError("生成结构未通过几何校验：" + "; ".join(c.message for c in report.checks if c.level == "error"))
    result.metadata["geometry_checks"] = [c.model_dump() for c in report.checks]
    return result
