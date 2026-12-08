"""Bounded, deterministic modeling operations shared by manual and AI builders.

Plans contain data, never Python or engine commands. Every operation produces an
unrelaxed geometry in memory; saving a version is the caller's explicit action.
Miller indices refer to the supplied lattice; a conventional cell is needed for
the usual crystallographic interpretation. ASE's ``surface`` layers are
equivalent-layer repeats, not counts of individual atomic planes.
"""
from __future__ import annotations

from math import gcd, prod
from typing import Annotated, Literal

import numpy as np
from ase.build import surface
from ase.data import atomic_numbers
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from matwork.models import Site, Structure, new_id
from matwork.science.recipes import MAX_RECIPE_ATOMS, StructureRecipe, build_recipe
from matwork.science.structures import (
    _revision,
    delete_sites,
    fix_sites,
    from_ase,
    make_supercell,
    to_ase,
    translate_sites,
    validate_structure,
)

LAYER_TOLERANCE_ANGSTROM = 0.15
SURFACE_NOTICE = "理想切面种子；表面终止、化学计量、极性、重构及稳定性未验证"
PositiveIndex = Annotated[int, Field(ge=1, le=MAX_RECIPE_ATOMS)]
Repeat = Annotated[int, Field(ge=1, le=40)]
MillerIndex = Annotated[int, Field(ge=-3, le=3)]
StrainPercent = Annotated[float, Field(ge=-20, le=20)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


def _element(value: str) -> str:
    if value not in atomic_numbers or value == "X":
        raise ValueError(f"未知元素：{value}")
    return value


class Selector(_Strict):
    """1-based indices resolve against the structure at the respective step."""

    mode: Literal["all", "indices", "element", "top", "bottom"]
    indices: list[PositiveIndex] | None = Field(default=None, min_length=1, max_length=MAX_RECIPE_ATOMS)
    element: str | None = None
    layers: int | None = Field(default=None, ge=1, le=100)

    @model_validator(mode="after")
    def selection_contract(self):
        if self.mode == "indices":
            if self.indices is None or self.element is not None or self.layers is not None:
                raise ValueError("编号选择需indices且不能带element/layers")
            if len(set(self.indices)) != len(self.indices):
                raise ValueError("原子编号不能重复")
        elif self.mode == "element":
            if self.element is None or self.indices is not None or self.layers is not None:
                raise ValueError("元素选择需element且不能带indices/layers")
            _element(self.element)
        elif self.mode in {"top", "bottom"}:
            if self.layers is None or self.indices is not None or self.element is not None:
                raise ValueError("表层选择需layers且不能带indices/element")
        elif any(value is not None for value in (self.indices, self.element, self.layers)):
            raise ValueError("全部原子选择不能带额外筛选条件")
        return self


class SupercellOperation(_Strict):
    op: Literal["supercell"]
    repeat: list[Repeat] = Field(min_length=3, max_length=3)


class CleaveOperation(_Strict):
    op: Literal["cleave"]
    miller: list[MillerIndex] = Field(min_length=3, max_length=3)
    layers: int = Field(ge=1, le=40)
    vacuum_gap_angstrom: float = Field(ge=2, le=100)

    @field_validator("miller")
    @classmethod
    def reduced_miller(cls, value):
        if gcd(*value) != 1:
            raise ValueError("Miller指标必须非全零且约为互素整数，如(1,1,1)")
        return value


class SubstituteOperation(_Strict):
    op: Literal["substitute"]
    selection: Selector
    element: str

    @field_validator("element")
    @classmethod
    def valid_element(cls, value):
        return _element(value)


class DeleteOperation(_Strict):
    op: Literal["delete"]
    selection: Selector


class TranslateOperation(_Strict):
    op: Literal["translate"]
    selection: Selector
    delta_angstrom: list[float] = Field(min_length=3, max_length=3)


class StrainOperation(_Strict):
    op: Literal["strain"]
    percent: list[StrainPercent] = Field(min_length=3, max_length=3)


class VacuumOperation(_Strict):
    op: Literal["vacuum"]
    gap_angstrom: float = Field(ge=2, le=100)


class WrapOperation(_Strict):
    op: Literal["wrap"]


class FixOperation(_Strict):
    op: Literal["fix"]
    selection: Selector
    fixed: bool


class AddAtomOperation(_Strict):
    op: Literal["add_atom"]
    element: str
    position_angstrom: list[float] = Field(min_length=3, max_length=3)

    @field_validator("element")
    @classmethod
    def valid_element(cls, value):
        return _element(value)


class RotateOperation(_Strict):
    op: Literal["rotate"]
    selection: Selector
    axis: list[float] = Field(min_length=3, max_length=3)
    angle_degrees: float = Field(ge=-360, le=360)
    center_angstrom: list[float] = Field(min_length=3, max_length=3)

    @field_validator("axis")
    @classmethod
    def nonzero_axis(cls, value):
        if np.linalg.norm(value) < 1e-10:
            raise ValueError("旋转轴不能为零")
        return value


class CopyOperation(_Strict):
    op: Literal["copy_atoms"]
    selection: Selector
    delta_angstrom: list[float] = Field(min_length=3, max_length=3)


class PositionOperation(_Strict):
    op: Literal["set_position"]
    index: PositiveIndex
    position_angstrom: list[float] = Field(min_length=3, max_length=3)


class CellOperation(_Strict):
    op: Literal["set_cell"]
    cell_angstrom: list[list[float]] = Field(min_length=3, max_length=3)
    scale_atoms: bool

    @field_validator("cell_angstrom")
    @classmethod
    def valid_cell(cls, value):
        matrix = np.asarray(value)
        if matrix.shape != (3, 3) or np.linalg.det(matrix) < 1e-6:
            raise ValueError("晶胞须为右手、非退化3×3矩阵")
        return value


class BasisSite(_Strict):
    element: str
    fractional: list[float] = Field(min_length=3, max_length=3)

    @field_validator("element")
    @classmethod
    def valid_element(cls, value):
        return _element(value)


class CrystalDefinition(_Strict):
    name: str = Field(default="自定义晶体", min_length=1, max_length=160)
    spacegroup: int = Field(ge=1, le=230)
    setting: int = Field(default=1, ge=1, le=2)
    cell_parameters: list[float] = Field(min_length=6, max_length=6)
    basis: list[BasisSite] = Field(min_length=1, max_length=64)

    @field_validator("cell_parameters")
    @classmethod
    def valid_cell(cls, value):
        from ase.geometry import cellpar_to_cell
        if any(v <= 0 or v > 200 for v in value[:3]) or any(v <= 0 or v >= 180 for v in value[3:]):
            raise ValueError("a/b/c须为0～200Å，角度须在0～180°之间")
        try:
            if np.linalg.det(cellpar_to_cell(value)) < 1e-6:
                raise ValueError("晶胞退化")
        except (AssertionError, ValueError) as error:
            raise ValueError("晶胞角度组合不构成有效三维晶胞") from error
        return value


ModelOperation = Annotated[
    SupercellOperation | CleaveOperation | SubstituteOperation | DeleteOperation
    | TranslateOperation | StrainOperation | VacuumOperation | WrapOperation | FixOperation
    | AddAtomOperation | RotateOperation | CopyOperation | PositionOperation | CellOperation,
    Field(discriminator="op"),
]


class StructurePlan(_Strict):
    source: Literal["recipe", "current", "definition"]
    recipe: StructureRecipe | None = None
    definition: CrystalDefinition | None = None
    operations: list[ModelOperation] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def source_contract(self):
        if (self.source == "recipe") != (self.recipe is not None):
            raise ValueError("新建结构必须提供recipe；使用当前结构时recipe必须为空")
        if (self.source == "definition") != (self.definition is not None):
            raise ValueError("自定义晶体须提供definition，其他模式不能带definition")
        if self.source == "current" and not self.operations:
            raise ValueError("编辑当前结构至少需要一个明确操作")
        return self


def _validate_plan(plan: StructurePlan | dict) -> StructurePlan:
    # Never trust model_construct/model_copy, nor a mutable list nested in a
    # frozen model. The schema is rechecked immediately before execution.
    return StructurePlan.model_validate(plan.model_dump() if isinstance(plan, StructurePlan) else plan)


def _slab_normal(structure: Structure) -> np.ndarray:
    if structure.pbc != (True, True, False):
        raise ValueError("此操作要求a/b周期、c非周期的表面结构")
    cell = np.asarray(structure.cell, dtype=float)
    normal = np.cross(cell[0], cell[1])
    area = float(np.linalg.norm(normal))
    if area < 1e-8:
        raise ValueError("表面晶胞的两个面内矢量不能共线")
    normal /= area
    if float(cell[2] @ normal) <= 1e-8:
        raise ValueError("表面c矢量需具有正的法向高度")
    return normal


def _planes(structure: Structure) -> list[list[int]]:
    heights = np.asarray([site.position for site in structure.sites]) @ _slab_normal(structure)
    groups: list[list[int]] = []
    anchor = 0.0
    for index in np.argsort(heights, kind="stable"):
        height = float(heights[index])
        if not groups or height - anchor > LAYER_TOLERANCE_ANGSTROM:
            groups.append([])
            anchor = height
        groups[-1].append(int(index))
    return groups


def resolve_selection(structure: Structure, selection: Selector | dict) -> list[int]:
    """Return zero-based indices; user-facing indices in the plan are one-based."""
    value = Selector.model_validate(selection.model_dump() if isinstance(selection, Selector) else selection)
    if value.mode == "all":
        indices = list(range(len(structure.sites)))
    elif value.mode == "indices":
        indices = [index - 1 for index in value.indices]
        if any(index >= len(structure.sites) for index in indices):
            raise ValueError(f"原子编号超出当前步骤的1—{len(structure.sites)}范围")
    elif value.mode == "element":
        indices = [i for i, site in enumerate(structure.sites) if site.symbol == value.element]
    else:
        planes = _planes(structure)
        if value.layers > len(planes):
            raise ValueError(f"只识别到{len(planes)}个原子平面，不能选择{value.layers}层")
        chosen = planes[-value.layers:] if value.mode == "top" else planes[:value.layers]
        indices = sorted(index for plane in chosen for index in plane)
    if not indices:
        raise ValueError("当前选择未匹配任何原子")
    return indices


def _selection_text(selection: Selector) -> str:
    if selection.mode == "all":
        return "全部原子"
    if selection.mode == "indices":
        return "编号" + ",".join(map(str, selection.indices))
    if selection.mode == "element":
        return f"所有{selection.element}原子"
    return f"{'顶部' if selection.mode == 'top' else '底部'}{selection.layers}个原子平面"


def _operation_text(operation: ModelOperation) -> str:
    if operation.op == "add_atom":
        return f"添加{operation.element}，位置{operation.position_angstrom}Å"
    if operation.op == "rotate":
        return f"旋转{_selection_text(operation.selection)} {operation.angle_degrees}°，轴{operation.axis}"
    if operation.op == "copy_atoms":
        return f"复制{_selection_text(operation.selection)}并平移{operation.delta_angstrom}Å"
    if operation.op == "set_position":
        return f"原子{operation.index}坐标设为{operation.position_angstrom}Å"
    if operation.op == "set_cell":
        return "修改晶胞，" + ("保持分数坐标" if operation.scale_atoms else "保持笛卡尔坐标")
    if operation.op == "supercell":
        return "扩胞" + "×".join(map(str, operation.repeat))
    if operation.op == "cleave":
        return (f"沿输入晶胞({','.join(map(str, operation.miller))})切面，"
                f"{operation.layers}个等价层，总真空间隙{operation.vacuum_gap_angstrom:g}Å")
    if operation.op == "substitute":
        return f"将{_selection_text(operation.selection)}替换为{operation.element}"
    if operation.op == "delete":
        return f"删除{_selection_text(operation.selection)}形成空位种子"
    if operation.op == "translate":
        return f"平移{_selection_text(operation.selection)}，Δr={operation.delta_angstrom}Å"
    if operation.op == "strain":
        return f"沿晶格a/b/c施加{operation.percent}%应变并同比缩放原子坐标"
    if operation.op == "vacuum":
        return f"设置总真空间隙为{operation.gap_angstrom:g}Å并居中"
    if operation.op == "wrap":
        return "仅沿周期方向折回晶胞"
    return f"{'固定' if operation.fixed else '解除固定'}{_selection_text(operation.selection)}"


def describe_plan(plan: StructurePlan | dict) -> list[str]:
    value = _validate_plan(plan)
    if value.source == "current":
        source = "以当前结构快照为起点"
    elif value.source == "definition":
        source = f"新建{value.definition.name}，空间群{value.definition.spacegroup}，设置{value.definition.setting}"
    else:
        recipe = value.recipe
        source = (f"新建{recipe.material} {recipe.crystal}，a={recipe.a_angstrom:g}Å"
                  + (f"，c={recipe.c_angstrom:g}Å，u={recipe.u:g}" if recipe.crystal == "wurtzite" else ""))
    return [source, *(_operation_text(operation) for operation in value.operations)]


def _clear_geometry_metadata(structure: Structure) -> None:
    provenance = structure.metadata.get("modeling_source_geometry")
    if not isinstance(provenance, dict):
        provenance = {}
        structure.metadata["modeling_source_geometry"] = provenance
    for key in ("recipe", "builder", "a_angstrom", "c_angstrom", "u",
                "crystal", "cubic", "supercell_repeat", "in_plane_directions"):
        if key in structure.metadata:
            provenance.setdefault(key, structure.metadata.pop(key))
    for key in ("geometry_checks", "minimum_neighbor_distance_angstrom", "plane_indices",
                "atomic_planes", "central_fixed_planes", "surface_area_angstrom2",
                "vacuum_gap_angstrom", "slab_thickness_angstrom"):
        structure.metadata.pop(key, None)
    if isinstance(structure.metadata.get("atom_parent_ids"), dict):
        ids = {site.atom_id for site in structure.sites}
        structure.metadata["atom_parent_ids"] = {
            atom_id: parent_id for atom_id, parent_id in structure.metadata["atom_parent_ids"].items()
            if atom_id in ids}
    else:
        structure.metadata.pop("atom_parent_ids", None)


def _refresh_surface_metadata(structure: Structure) -> None:
    if structure.pbc != (True, True, False):
        return
    normal = _slab_normal(structure)
    cell = np.asarray(structure.cell)
    heights = np.asarray([site.position for site in structure.sites]) @ normal
    thickness = float(np.ptp(heights))
    structure.metadata.update({"kind": "slab", "atomic_planes": len(_planes(structure)),
        "layer_tolerance_angstrom": LAYER_TOLERANCE_ANGSTROM,
        "vacuum_definition": "cell_height_along_surface_normal_minus_outermost_atomic_extent",
        "vacuum_gap_angstrom": float(cell[2] @ normal) - thickness,
        "slab_thickness_angstrom": thickness,
        "surface_area_angstrom2": float(np.linalg.norm(np.cross(cell[0], cell[1])))})


def _ensure_count(count: int) -> None:
    if count > MAX_RECIPE_ATOMS:
        raise ValueError(f"预览建模上限为{MAX_RECIPE_ATOMS}个原子；当前步骤预计{count}个")


def _check_geometry(structure: Structure) -> None:
    # Revalidate model fields too, since deterministic operations intentionally
    # use copies of the mutable shared Structure contract.
    Structure.model_validate(structure.model_dump())
    _ensure_count(len(structure.sites))
    if structure.pbc == (True, True, False):
        normal = _slab_normal(structure)
        heights = np.asarray([site.position for site in structure.sites]) @ normal
        gap = float(np.asarray(structure.cell)[2] @ normal) - float(np.ptp(heights))
        if gap <= 1e-8:
            raise ValueError("表面法向总真空间隙必须为正；原子跨出当前晶胞，请先增加真空或减小位移")
    report = validate_structure(structure)
    if not report.valid:
        raise ValueError("结构未通过几何校验：" + "；".join(c.message for c in report.checks if c.level == "error"))
    structure.metadata["geometry_checks"] = [check.model_dump() for check in report.checks]


def _cleave(structure: Structure, operation: CleaveOperation) -> Structure:
    if not all(structure.pbc):
        raise ValueError("切面需要三维周期体相晶胞；已含真空的slab不能再次切面")
    provenance = structure.metadata.get("modeling_source_geometry", {})
    if not isinstance(provenance, dict):
        provenance = {}
    recipe = structure.metadata.get("recipe", provenance.get("recipe", {}))
    if not isinstance(recipe, dict):
        recipe = {}
    source_builder = structure.metadata.get("builder", provenance.get("builder"))
    known_crystal = structure.metadata.get("crystal", provenance.get("crystal", recipe.get("crystal")))
    known_cubic = structure.metadata.get("cubic", provenance.get("cubic", recipe.get("cubic")))
    gram = np.asarray(structure.cell) @ np.asarray(structure.cell).T
    legacy_si_primitive = source_builder == "ase.bulk" and not np.allclose(gram, np.diag(np.diag(gram)), atol=1e-8)
    if (known_crystal in {"diamond", "zincblende"} and known_cubic is False) or legacy_si_primitive:
        raise ValueError("切面需常规晶胞；请先用cubic=true重建体相，避免将原胞指标误作常规Miller指标")
    if any(any(site.fixed) and not all(site.fixed) for site in structure.sites):
        raise ValueError("切面会旋转坐标轴；请先解除部分方向固定约束，避免错误变换笛卡尔约束")
    _ensure_count(len(structure.sites) * operation.layers)
    atoms = to_ase(structure)
    atoms.set_constraint()  # per-atom arrays preserve all-free/all-fixed masks
    slab = surface(atoms, operation.miller, operation.layers,
                   vacuum=operation.vacuum_gap_angstrom / 2, periodic=False)
    source_ids = list(slab.arrays["matwork_atom_id"])
    seen: set[str] = set()
    ids = []
    for source_id in source_ids:
        old = str(source_id)
        ids.append(old if old not in seen else new_id())
        seen.add(old)
    result = from_ase(slab, f"{structure.name} ({','.join(map(str, operation.miller))})切面",
                      structure.id, ids)
    result.metadata.update({"kind": "slab", "miller": operation.miller,
        "miller_basis": "input_cell_conventional_cell_required_for_standard_indices",
        "equivalent_layers": operation.layers, "reconstruction_seed": "ideal",
        "atom_parent_ids": {new: str(old) for new, old in zip(ids, source_ids)},
        "notice": SURFACE_NOTICE,
        "source_urls": ["https://docs.ase-lib.org/ase/build/surface.html#ase.build.surface"]})
    return result


def _apply(structure: Structure, operation: ModelOperation) -> tuple[Structure, int]:
    selected = resolve_selection(structure, operation.selection) if hasattr(operation, "selection") else None
    ids = [structure.sites[i].atom_id for i in selected] if selected is not None else []
    affected = len(selected) if selected is not None else len(structure.sites)
    if operation.op == "supercell":
        _ensure_count(len(structure.sites) * prod(operation.repeat))
        if structure.pbc == (True, True, False) and operation.repeat[2] != 1:
            raise ValueError("表面扩胞只能扩展面内方向；沿真空方向复制会产生多个slab")
        result = make_supercell(structure, tuple(operation.repeat))
        affected = len(result.sites) - len(structure.sites)
    elif operation.op == "cleave":
        result = _cleave(structure, operation)
        affected = len(result.sites)
    elif operation.op == "substitute":
        result = _revision(structure, "substitute")
        affected = sum(result.sites[index].symbol != operation.element for index in selected)
        for index in selected:
            result.sites[index].symbol = operation.element
            result.sites[index].species_label = None
    elif operation.op == "delete":
        result = delete_sites(structure, ids)
    elif operation.op == "translate":
        result = translate_sites(structure, ids, operation.delta_angstrom)
    elif operation.op == "fix":
        result = fix_sites(structure, ids, operation.fixed)
        affected = sum(structure.sites[index].fixed != (operation.fixed,) * 3 for index in selected)
    elif operation.op == "add_atom":
        _ensure_count(len(structure.sites) + 1)
        result = _revision(structure, "add_atom")
        result.sites.append(Site(symbol=operation.element, position=tuple(operation.position_angstrom)))
        affected = 1
    elif operation.op == "copy_atoms":
        _ensure_count(len(structure.sites) + len(selected))
        result = _revision(structure, "copy_atoms")
        for i in selected:
            site = structure.sites[i].model_copy(deep=True)
            site.atom_id = new_id()
            site.position = tuple(np.asarray(site.position) + operation.delta_angstrom)
            result.sites.append(site)
    elif operation.op == "set_position":
        if operation.index > len(structure.sites):
            raise ValueError("原子序号超出当前结构")
        result = _revision(structure, "set_position")
        result.sites[operation.index - 1].position = tuple(operation.position_angstrom)
        affected = 1
    elif operation.op == "rotate":
        result = _revision(structure, "rotate")
        axis = np.asarray(operation.axis) / np.linalg.norm(operation.axis)
        theta = np.deg2rad(operation.angle_degrees)
        cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rotation = np.eye(3) * np.cos(theta) + (1 - np.cos(theta)) * np.outer(axis, axis) + np.sin(theta) * cross
        center = np.asarray(operation.center_angstrom)
        for i in selected:
            result.sites[i].position = tuple(rotation @ (np.asarray(structure.sites[i].position) - center) + center)
    else:
        atoms = to_ase(structure)
        atoms.set_constraint()
        if operation.op == "set_cell":
            if operation.scale_atoms and abs(np.linalg.det(atoms.cell.array)) < 1e-8:
                raise ValueError("退化晶胞不能保持分数坐标")
            atoms.set_cell(operation.cell_angstrom, scale_atoms=operation.scale_atoms)
        elif operation.op == "strain":
            if abs(float(np.linalg.det(atoms.cell.array))) < 1e-8:
                raise ValueError("应变操作要求非退化三维晶胞，以保持分数坐标")
            factors = 1 + np.asarray(operation.percent) / 100
            atoms.set_cell(atoms.cell.array * factors[:, None], scale_atoms=True)
        elif operation.op == "vacuum":
            normal = _slab_normal(structure)
            heights = atoms.positions @ normal
            thickness = float(np.ptp(heights))
            new_height = thickness + operation.gap_angstrom
            cell = atoms.cell.array.copy()
            cell[2] += (new_height - float(cell[2] @ normal)) * normal
            atoms.set_cell(cell, scale_atoms=False)
            atoms.positions += (operation.gap_angstrom / 2 - float(heights.min())) * normal
        else:
            before = atoms.positions.copy()
            atoms.wrap(pbc=structure.pbc)
            affected = int(np.count_nonzero(np.linalg.norm(atoms.positions - before, axis=1) > 1e-8))
        result = from_ase(atoms, structure.name, structure.id)
    _clear_geometry_metadata(result)
    _refresh_surface_metadata(result)
    result.metadata["optimized"] = False
    result.metadata["initial_guess"] = True
    return result, affected


def execute_plan(plan: StructurePlan | dict, current: Structure | None = None) -> Structure:
    """Build a fresh version in memory, atomically: failure never mutates input.

    A successful result is geometry-checked after every step. No engine job,
    disk write, network access, or energy/stability assertion occurs here.
    """
    value = _validate_plan(plan)
    if value.source == "current":
        if current is None:
            raise ValueError("此方案需要当前结构；请先选择一个结构版本")
        checked = Structure.model_validate(current.model_dump())
        _ensure_count(len(checked.sites))
        result = _revision(checked, "modeling_plan")
        parent_id = current.id
    elif value.source == "definition":
        from ase.spacegroup import Spacegroup, crystal
        definition = value.definition
        group = Spacegroup(definition.spacegroup, setting=definition.setting)
        # Bound the expansion before allocating atom arrays.
        _ensure_count(len(definition.basis) * group.nsymop)
        from ase.geometry import cellpar_to_cell
        cell = cellpar_to_cell(definition.cell_parameters)
        metric = cell @ cell.T
        for rotation in group.get_rotations():
            if not np.allclose(rotation.T @ metric @ rotation, metric, rtol=1e-6, atol=1e-6):
                raise ValueError("晶胞参数与所选空间群对称性不兼容")
        atoms = crystal([row.element for row in definition.basis],
                        basis=[row.fractional for row in definition.basis],
                        spacegroup=definition.spacegroup, setting=definition.setting,
                        cellpar=definition.cell_parameters, onduplicates="error")
        result = from_ase(atoms, definition.name)
        result.metadata.update(spacegroup=definition.spacegroup, spacegroup_setting=definition.setting,
                               crystal_definition=definition.model_dump())
        parent_id = None
    else:
        result = build_recipe(value.recipe)
        parent_id = None
    _check_geometry(result)
    steps = []
    for number, operation in enumerate(value.operations, start=1):
        before = len(result.sites)
        try:
            result, affected = _apply(result, operation)
            _check_geometry(result)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"第{number}步（{operation.op}）失败：{exc}") from exc
        steps.append({"step": number, "op": operation.op, "summary": _operation_text(operation),
                      "affected_atoms": affected, "before_atoms": before, "after_atoms": len(result.sites)})
    result.parent_id = parent_id
    result.metadata.update({"modeling_plan": value.model_dump(), "modeling_steps": steps,
        "modeling_summary": describe_plan(value), "optimized": False, "initial_guess": True,
        "scientific_validation": "geometry_sanity_only_not_energy_or_stability",
        "modeling_notice": "操作按确定性几何规则执行；尚未弛豫，不保证缺陷电荷态、终止、极性或稳定性"})
    return result


def operation_catalog():
    """Machine-discoverable contract shared by native controls, AI and Codex."""
    return {"version": "2", "preview_endpoint": "/structures/build", "save_required": True,
            "length_unit": "angstrom", "angle_unit": "degree", "index_origin": 1,
            "operations": ["supercell", "cleave", "substitute", "delete", "translate", "strain", "vacuum",
                           "wrap", "fix", "add_atom", "rotate", "copy_atoms", "set_position", "set_cell"],
            "schema": StructurePlan.model_json_schema(),
            "result_scope": "unrelaxed_geometry", "generated_code_execution": False}


def measure_selection(structure, indices):
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(structure.sites) for i in indices):
        raise ValueError("测量原子选择无效")
    atoms = to_ase(structure)
    mic = any(structure.pbc)
    if len(indices) == 2:
        return {"quantity": "distance", "value": float(atoms.get_distance(*indices, mic=mic)), "unit": "Å"}
    if len(indices) == 3:
        return {"quantity": "angle", "value": float(atoms.get_angle(*indices, mic=mic)), "unit": "°"}
    if len(indices) == 4:
        return {"quantity": "dihedral", "value": float(atoms.get_dihedral(*indices, mic=mic)), "unit": "°"}
    raise ValueError("请选择2、3或4个原子")
