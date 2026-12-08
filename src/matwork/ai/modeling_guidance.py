"""Local, lossless clarification for simple new crystal/surface requests.

This module performs no network requests and supplies no material constants.
Reference values belong in a visible, confirmed UI step, never in the parser.
Only a fully consumed, finite build request is eligible for this form; complex
operations remain with the regular plan workflow rather than being discarded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from math import gcd, isfinite, prod
from typing import Any, Mapping

from matwork.ai.intent import _EQUIVALENT_LAYERS
from matwork.ai.modeling import _MATERIALS, _NUMBER, _UNIT, _question
from matwork.models import Structure
from matwork.science.recipes import MAX_RECIPE_ATOMS

_CRYSTALS = {"diamond": "diamond", "金刚石": "diamond", "zincblende": "zincblende",
             "闪锌矿": "zincblende", "wurtzite": "wurtzite", "纤锌矿": "wurtzite"}
_CRYSTAL_LABELS = {"diamond": "金刚石", "zincblende": "闪锌矿", "wurtzite": "纤锌矿"}
_FIELDS = {"a_angstrom", "c_angstrom", "u", "miller", "layers", "vacuum_gap_angstrom"}


def _validated_value(name: str, value: Any) -> Any:
    if name == "miller":
        if (not isinstance(value, (list, tuple)) or len(value) != 3
                or any(type(v) is not int or not -3 <= v <= 3 for v in value)
                or gcd(*value) != 1):
            raise ValueError("Miller指数须为三个互素的-3至3整数，例如(0,0,1)")
        return tuple(value)
    if name == "layers":
        if type(value) is not int or not 1 <= value <= 40:
            raise ValueError("等价晶面层数须为1至40的整数")
        return value
    if name not in _FIELDS:
        raise ValueError(f"不支持补齐字段：{name}")
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name}必须是有限数值")
    number = float(value)
    if name == "u":
        if not 0 < number < 0.5:
            raise ValueError("纤锌矿内部坐标u须在0和0.5之间")
    else:
        upper = {"a_angstrom": 15, "c_angstrom": 30, "vacuum_gap_angstrom": 100}[name]
        if not 2 <= number <= upper:
            raise ValueError(f"{name}须在2至{upper}Å之间")
    return number


def _number(value: float) -> str:
    return format(Decimal(str(value)), "f")


@dataclass(frozen=True)
class BuildGuidance:
    original_question: str
    material: str
    crystal: str
    is_surface: bool
    repeat: tuple[int, int, int] = (1, 1, 1)
    missing_fields: tuple[str, ...] = ()
    values: dict[str, Any] = field(default_factory=dict)
    primitive: bool = False

    def resolved_question(self, values: Mapping[str, Any]) -> str:
        """Normalize the understood build, adding only confirmed missing values.

        The original question remains in ``original_question`` for the UI and
        provenance. Surface repetition always follows the cut, independently of
        where appended clarification text was written by the user.
        """
        fresh = inspect_build_request(self.original_question)
        if fresh is None:
            raise ValueError("原指令已超出简单建模补齐范围，请重新检查")
        if not isinstance(values, Mapping):
            raise ValueError("补齐参数必须按字段提供")
        resolved = dict(fresh.values)
        for name, value in values.items():
            checked = _validated_value(name, value)
            if name in resolved:
                if checked != resolved[name]:
                    raise ValueError(f"不能覆盖原指令明确给出的{name}；请先修改原指令")
            elif name not in fresh.missing_fields:
                raise ValueError(f"{name}不是此请求待补齐的参数")
            resolved[name] = checked
        absent = [name for name in fresh.missing_fields if name not in resolved]
        if absent:
            raise ValueError("仍需补齐：" + "、".join(absent))
        base_count = 4 if fresh.crystal == "wurtzite" else 2 if fresh.primitive else 8
        count = base_count * prod(fresh.repeat) * (resolved["layers"] if fresh.is_surface else 1)
        if count > MAX_RECIPE_ATOMS:
            raise ValueError(f"预计{count}个原子，超过预览上限{MAX_RECIPE_ATOMS}；请降低重复次数或晶面层数")
        head = f"构建{fresh.material}{_CRYSTAL_LABELS[fresh.crystal]}"
        if fresh.primitive:
            head += "原胞"
        if fresh.is_surface:
            head += "(" + ",".join(map(str, resolved["miller"])) + ")表面"
        else:
            head += "体相"
        parts = [head]
        for source, target in (("a_angstrom", "a"), ("c_angstrom", "c"), ("u", "u")):
            if source in resolved:
                parts.append(f"{target}={_number(resolved[source])}" + ("" if source == "u" else "Å"))
        if fresh.is_surface:
            parts.extend([f"{resolved['layers']}个晶面层", f"真空{_number(resolved['vacuum_gap_angstrom'])}Å"])
        parts.append("×".join(map(str, fresh.repeat)) + "超胞")
        return "，".join(parts)


def inspect_build_request(question: str, current: Structure | None = None) -> BuildGuidance | None:
    """Return actionable missing fields before spending a provider request.

    ``None`` means this is not a fully understood simple new build, not that it
    is valid. The normal plan path must retain all its semantic checks. Invalid
    explicit values and conflicting fields raise an actionable ``ValueError``.
    """
    if current is not None:
        return None
    original = _question(question)
    working = original.replace("（", "(").replace("）", ")").replace("×", "x").replace("*", "x").replace("−", "-")

    def take(pattern: str, label: str):
        nonlocal working
        matches = list(re.finditer(pattern, working, re.I))
        if len(matches) > 1:
            raise ValueError(f"{label}重复或冲突，请只保留一个明确值")
        if not matches:
            return None
        match = matches[0]
        working = working[:match.start()] + " " * len(match[0]) + working[match.end():]
        return match

    aliases = "|".join(re.escape(alias) for alias in sorted(_MATERIALS, key=len, reverse=True))
    material_match = take(rf"^\s*(?:(?:请|帮我|生成|建立|构建|搭建|创建|一个|build|create|make)\s*)*({aliases})(?![a-z])(?:的)?", "材料")
    if material_match is None:
        return None
    material, crystal = _MATERIALS[material_match[1].lower()]
    phase = take(r"diamond|zincblende|wurtzite|金刚石|闪锌矿|纤锌矿", "晶型")
    if phase and _CRYSTALS[phase[0].lower()] != crystal:
        raise ValueError("指定晶型不在该材料当前支持范围内，不能自动替换")
    surface = bool(take(r"(?:的)?(?:表面(?:结构|模型)?|slab|surface|切面|劈裂|切割)", "表面类型"))
    bulk = take(r"bulk|体相(?:结构|模型)?", "体相类型")
    if surface and bulk:
        raise ValueError("体相与表面要求冲突，请只选择一种新建目标")
    primitive = bool(take(r"primitive|原胞", "原胞选择"))
    conventional = take(r"cubic|立方|常规胞", "常规胞选择")
    if primitive and conventional:
        raise ValueError("原胞与常规胞要求冲突")
    if conventional and crystal == "wurtzite":
        raise ValueError("当前GaN/AlN使用纤锌矿六方晶胞，不支持静默替换为立方晶型")
    if primitive and surface and crystal != "wurtzite":
        raise ValueError("切面需要常规晶胞，不能把原胞指数当作常规Miller指数")
    values: dict[str, Any] = {}
    for short, name in (("a", "a_angstrom"), ("c", "c_angstrom"), ("u", "u")):
        prefix = rf"(?<![a-z]){short}\s*="
        if short == "a":
            prefix += r"|晶格常数\s*[=:：]?"
        unit = _UNIT if short != "u" else ""
        match = take(rf"(?:{prefix})\s*({_NUMBER})\s*{unit}", f"晶格参数{short}")
        if match:
            values[name] = _validated_value(name, float(match[1]))
    if crystal != "wurtzite" and ("c_angstrom" in values or "u" in values):
        raise ValueError("当前立方晶型不接受独立的c或u参数")
    miller = take(r"(?:沿\s*)?\(\s*([+-]?[0-3])\s*[, ]?\s*([+-]?[0-3])\s*[, ]?\s*([+-]?[0-3])\s*\)", "Miller指数")
    if surface:
        bare_miller = take(r"(?<!\d)([01])([01])([01])(?!\d)", "Miller指数")
        if miller and bare_miller:
            raise ValueError("Miller指数重复或冲突，请只保留一个明确值")
        miller = miller or bare_miller
    if miller:
        values["miller"] = _validated_value("miller", tuple(int(miller[i]) for i in (1, 2, 3)))
    layers = take(_EQUIVALENT_LAYERS, "等价晶面层数")
    if layers:
        values["layers"] = _validated_value("layers", int(layers[1] or layers[2]))
    vacuum = take(rf"(?:vacuum|(?:总)?真空(?:间隙|层)?)\s*[=:：]?\s*({_NUMBER})\s*{_UNIT}", "总真空间隙")
    if vacuum:
        values["vacuum_gap_angstrom"] = _validated_value("vacuum_gap_angstrom", float(vacuum[1]))
    elif surface:
        # A reviewed natural-language interpretation can identify the need for
        # vacuum while leaving its size open for this explicit parameter card.
        take(r"(?:^|(?<=[,，。]))\s*(?:设置|添加|保留)?(?:总)?真空(?:层|间隙)?(?:待定|待确认|未指定)?(?=\s*(?:[,，。]|$))",
             "待确认真空间隙")
    if not surface and any(key in values for key in ("miller", "layers", "vacuum_gap_angstrom")):
        return None
    repeat_3d = take(r"(?<![\d.x])([+-]?\d+)\s*x\s*([+-]?\d+)\s*x\s*([+-]?\d+)(?![\d.x])", "超胞重复次数")
    repeat_2d = take(r"(?<![\d.x])([+-]?\d+)\s*x\s*([+-]?\d+)(?![\d.x])", "面内重复次数")
    if repeat_3d and repeat_2d:
        raise ValueError("重复次数重复或冲突，请只给出一组明确值")
    if repeat_2d and not surface:
        raise ValueError("二维重复次数用于表面面内扩胞；体相请写完整的nx×ny×nz")
    repeat = (tuple(int(repeat_3d[i]) for i in (1, 2, 3)) if repeat_3d
              else (int(repeat_2d[1]), int(repeat_2d[2]), 1) if repeat_2d else (1, 1, 1))
    if any(not 1 <= value <= 40 for value in repeat):
        raise ValueError("每个方向重复次数须为1至40的整数")
    # Preview is a UI action, not a change to geometry. Consume only a complete
    # positive clause; e.g. '不要预览', '预览能带' and '预览后弛豫' remain unhandled.
    working = re.sub(r"(?:^|(?<=[,，。]))\s*(?:并且|然后|并)?(?:先|仅)?预览(?:结构|模型)?\s*(?=[,，。]|$)", "", working)
    working = re.sub(r"晶体结构|晶体|结构|理想|未重构|unreconstructed|ideal|超胞|supercell|重复|面内|建立|构建|生成", "", working, flags=re.I)
    if re.sub(r"[\s,，。:：]", "", working):
        return None
    missing = []
    if material != "Si" and "a_angstrom" not in values:
        missing.append("a_angstrom")
    if crystal == "wurtzite":
        missing.extend(name for name in ("c_angstrom", "u") if name not in values)
    if surface:
        missing.extend(name for name in ("miller", "layers", "vacuum_gap_angstrom") if name not in values)
    return BuildGuidance(original_question=original, material=material, crystal=crystal,
                         is_surface=surface, repeat=repeat, missing_fields=tuple(missing),
                         values=values, primitive=primitive)
