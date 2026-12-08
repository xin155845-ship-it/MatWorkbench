"""Reviewable modeling plans: language proposes data, local builders make atoms.

The offline grammar consumes every instruction. Cloud output has the same finite
operation schema, explicit source binding, and material parameter checks. Neither
path runs generated code, submits a calculation, nor claims a relaxed structure.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from matwork.ai.connections import AIClient, _check_cancel
from matwork.ai.intent import _EQUIVALENT_LAYERS
from matwork.ai.operations import propose_structure
from matwork.ai.provider import AIProviderError
from matwork.models import Structure
from matwork.science.modeling import StructurePlan, describe_plan, execute_plan


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class _PlanResponse(_Strict):
    plan: StructurePlan | None
    assumptions: list[str] = Field(max_length=20)
    refusal: str | None = Field(default=None, max_length=1200)

    @model_validator(mode="after")
    def plan_or_refusal(self):
        if (self.plan is None) == (not self.refusal):
            raise ValueError("必须给出计划或拒绝原因，不能同时给出或全部省略")
        if any(len(item) > 1200 for item in self.assumptions):
            raise ValueError("单条建模假设过长")
        return self


def structure_fingerprint(structure: Structure) -> str:
    """Bind atom numbering and geometry without disclosing them to a service."""
    data = structure.model_dump(mode="json", include={"id", "cell", "pbc", "sites"})
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


class ModelingProposal(_Strict):
    question: str = Field(min_length=1, max_length=2000)
    plan: StructurePlan
    assumptions: list[str]
    warnings: list[str] = Field(default_factory=list)
    mode: str
    model: str | None = None
    current_structure_id: str | None = None
    current_fingerprint: str | None = None
    automatic_execution: Literal[False] = False

    @model_validator(mode="after")
    def source_is_bound(self):
        if self.plan.source == "current":
            if not self.current_structure_id or not self.current_fingerprint:
                raise ValueError("当前结构计划必须绑定原始结构")
            if not self.plan.operations:
                raise ValueError("当前结构计划至少需要一个操作")
        elif self.current_structure_id is not None or self.current_fingerprint is not None:
            raise ValueError("新建结构计划不能绑定当前结构")
        return self

    def build(self, current: Structure | None = None, *, cancel_event=None) -> Structure:
        checked = ModelingProposal.model_validate(self.model_dump())
        _check_cancel(cancel_event)
        if checked.plan.source == "current":
            if (current is None or current.id != checked.current_structure_id
                    or structure_fingerprint(current) != checked.current_fingerprint):
                raise ValueError("当前结构已改变或缺失，请重新生成并预览计划")
        elif current is not None:
            raise ValueError("新建计划不接受当前结构，请切换模式后重新生成")
        result = execute_plan(checked.plan, current=current)
        _check_cancel(cancel_event)
        provenance = {"question": checked.question, "mode": checked.mode,
            "model": checked.model, "assumptions": list(checked.assumptions),
            "notice": "确定性几何建模预览；未进行能量优化或稳定性验证"}
        result.metadata["recipe_provenance"] = provenance
        result.metadata["modeling_provenance"] = {**provenance,
            "plan": checked.plan.model_dump(mode="json"),
            "steps": describe_plan(checked.plan),
            "source_structure_id": checked.current_structure_id,
            "source_fingerprint": checked.current_fingerprint,
            "automatic_execution": False}
        return result


_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_UNIT = r"(?:angstrom|Å|å|埃)?"
_MATERIALS = {
    "si": ("Si", "diamond"), "硅": ("Si", "diamond"),
    "ge": ("Ge", "diamond"), "锗": ("Ge", "diamond"),
    "c": ("C", "diamond"), "碳": ("C", "diamond"),
    "gaas": ("GaAs", "zincblende"), "砷化镓": ("GaAs", "zincblende"),
    "sic": ("SiC", "zincblende"), "3c-sic": ("SiC", "zincblende"), "碳化硅": ("SiC", "zincblende"),
    "alas": ("AlAs", "zincblende"), "砷化铝": ("AlAs", "zincblende"),
    "inp": ("InP", "zincblende"), "磷化铟": ("InP", "zincblende"),
    "gan": ("GaN", "wurtzite"), "氮化镓": ("GaN", "wurtzite"),
    "aln": ("AlN", "wurtzite"), "氮化铝": ("AlN", "wurtzite"),
}
_SELECTOR = (r"(?:第\s*\d+\s*个?\s*(?:原子|位点)|(?:顶部|底部|上部|下部)\s*\d+\s*层(?:原子)?|"
             r"(?:所选|选中)(?:的)?(?:原子|位点)?|(?:所有|全部)(?:的)?(?:[A-Z][a-z]?\s*)?原子|[A-Z][a-z]?\s*原子)")
_UNSUPPORTED = (r"吸附|钝化|二聚|屈曲|异质结|异质界面|聚合物|非晶|纳米管|"
                r"adsorb|adsorption|passivat|dimer|buckl|heterostruct|polymer|amorphous|nanotube|"
                r"石墨|graphite|graphene|lonsdaleite|(?:2h|4h|6h|15r)\s*[-－]?\s*(?:sic|碳化硅)|"
                r"(?:sic|碳化硅)\s*[-－]?\s*(?:2h|4h|6h|15r)|"
                r"(?<!未)重构|(?<!un)reconstruct")
_UNSUPPORTED_CONDITIONS = (r"终止|termination|terminated|温度|temperature|外电场|电场|electric\s+field|"
                           r"带电|电荷态|charge\s+state|磁性|magneti|自旋|spin|"
                           r"\d\s*(?:K|℃|°C)(?![a-z])|111\)?\s*[AB](?![a-z])")


def _without_known_negative_geometry(text: str) -> str:
    # Only a whole, finite prohibition clause can be consumed. For example,
    # '不要重构并添加原子' is not erased as though all its requests were negative.
    pattern = (r"(?:^|(?<=[,，。;；\n]))\s*(?:(?:不要|无需|不需要|不允许|不许|禁止|避免|别|不做|不进行|不|无)(?:进行)?\s*"
               r"(?:重构|吸附|钝化)|(?:no|without|do\s+not)\s+(?:reconstruction|reconstruct|adsorption|adsorb|passivation|passivate))"
               r"\s*(?=[,，。;；\n]|$)")
    return re.sub(pattern, lambda match: " " * len(match[0]), text, flags=re.I)


def _check_miller_notation(text: str, *, surface: bool = False) -> None:
    """Reject four-index/ambiguous facets before three-index parsers see them."""
    if not surface and not re.search(r"表面|薄片|薄膜|切面|劈裂|slab|surface|cleav", text, re.I):
        return
    for match in re.finditer(r"[（(]([+\-−\d,，\s]+)[）)]", text):
        contents = match[1].replace("−", "-").replace("，", ",")
        if not re.fullmatch(r"\s*[+-]?\d\s*[, ]?\s*[+-]?\d\s*[, ]?\s*[+-]?\d\s*", contents):
            raise ValueError("当前切面使用三个Miller指数；四指数或多位数写法不能静默转换。GaN(0001)请明确改写为三指数(0,0,1)，其他晶面请核对晶胞基矢后输入")


def _question(text: str) -> str:
    if not isinstance(text, str) or not text.strip() or len(text) > 2000 or "\0" in text:
        raise ValueError("建模指令须为1—2000字符")
    if re.search(r"[`{};]|(?:exec|eval|import|subprocess)\s*\(", text, re.I):
        raise ValueError("仅支持有限结构操作，不接受代码或任意脚本")
    # All length fields in the finite plan are angstroms. A model must never
    # discard an explicit unit and keep its numeric value (5.43 nm != 5.43 Å).
    # Deliberately reject other units before any network request; this is not a
    # partial unit converter. Numeric context avoids confusing an element such
    # as Pm with the length abbreviation pm.
    other_unit = (r"(?:nanomet(?:er|re)s?|picomet(?:er|re)s?|micromet(?:er|re)s?|"
                  r"millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|"
                  r"bohrs?|a\s*\.\s*u\s*\.?|au|a[0₀]|nm|pm|[uμµ]m|mm|cm|m)(?![A-Za-z])")
    if (re.search(rf"(?:{_NUMBER}|[零一二三四五六七八九十百千万两]+)\s*[（(\[]?\s*{other_unit}", text, re.I)
            or re.search(rf"(?:单位|units?)\s*(?:为|是|用|采用|is|are|:|：|=)?\s*{other_unit}", text, re.I)
            or re.search(rf"[（(\[]\s*{other_unit}\s*[）)\]]", text, re.I)
            or re.search(r"纳米|皮米|微米|毫米|厘米|波尔|玻尔|原子单位|atomic[\s_-]+units?", text, re.I)):
        raise ValueError("当前建模长度仅支持Å、angstrom或埃；请先将nm、pm、bohr等单位换算为Å再输入")
    if re.search(_UNSUPPORTED, _without_known_negative_geometry(text), re.I):
        raise ValueError("本轮通用建模不支持吸附能计算、钝化、重构或异质界面；请使用对应专用工具")
    return text.strip()


def _selected_indices(indices, current: Structure | None) -> list[int]:
    if indices is None:
        return []
    if not isinstance(indices, (list, tuple)) or any(type(i) is not int for i in indices):
        raise ValueError("所选原子索引必须是从1开始的整数列表")
    values = list(indices)
    if (len(set(values)) != len(values) or any(i < 1 for i in values)
            or values and (current is None or max(values) > len(current.sites))):
        raise ValueError("所选原子索引重复、越界或当前结构不存在")
    return values


def _selector(text: str, selected: list[int]) -> dict:
    text = text.strip()
    if match := re.fullmatch(r"第\s*(\d+)\s*个?\s*(?:原子|位点)", text):
        return {"mode": "indices", "indices": [int(match[1])]}
    if match := re.fullmatch(r"(顶部|底部|上部|下部)\s*(\d+)\s*层(?:原子)?", text):
        return {"mode": "top" if match[1] in {"顶部", "上部"} else "bottom", "layers": int(match[2])}
    if re.fullmatch(r"(?:所选|选中)(?:的)?(?:原子|位点)?", text):
        if not selected:
            raise ValueError("没有选中原子，请先选择原子或给出第几个原子")
        return {"mode": "indices", "indices": selected}
    if re.fullmatch(r"(?:所有|全部)(?:的)?原子", text):
        return {"mode": "all"}
    if match := re.fullmatch(r"(?:(?:所有|全部)(?:的)?)?([A-Z][a-z]?)\s*原子", text):
        return {"mode": "element", "element": match[1]}
    raise ValueError("原子选择条件不明确，请使用第1个原子、所选原子、Si原子或底部2层")


def _rule_plan(question: str, current: Structure | None, selected: list[int]) -> tuple[StructurePlan, list[str]]:
    if current is None:
        try:
            legacy = propose_structure(question)
        except ValueError:
            pass
        else:
            return StructurePlan(source="recipe", recipe=legacy.recipe), legacy.assumptions

    # Replace consumed tokens with equally long spaces so operation order remains
    # tied to the user's wording, even when parameters appear in later clauses.
    working = _without_known_negative_geometry(question).replace("（", "(").replace("）", ")").replace("×", "x").replace("*", "x").replace("−", "-")
    assumptions: list[str] = []
    operations: list[tuple[int, dict]] = []

    def erase(match):
        nonlocal working
        working = working[:match.start()] + " " * (match.end() - match.start()) + working[match.end():]

    def take(pattern, label, flags=re.I):
        matches = list(re.finditer(pattern, working, flags))
        if len(matches) > 1:
            raise ValueError(f"{label}重复或冲突，请分开执行或只给出一个明确值")
        if matches:
            erase(matches[0])
            return matches[0]
        return None

    def discard(pattern):
        nonlocal working
        working = re.sub(pattern, lambda m: " " * len(m[0]), working, flags=re.I)

    recipe = None
    if current is not None:
        marker = take(r"^\s*(?:请|帮我)?\s*(?:当前结构|现有结构|所选结构|current\s+structure)", "源结构")
        if marker is None:
            raise ValueError("基于当前结构操作时，请以“当前结构，”开始；新建结构请切换模式")
    else:
        if re.search(r"当前结构|现有结构|所选结构|current\s+structure", working, re.I):
            raise ValueError("请先选定当前结构并切换到“基于当前结构”模式")
        aliases = "|".join(sorted(_MATERIALS, key=len, reverse=True))
        marker = take(rf"^\s*(?:(?:请|帮我|生成|建立|构建|搭建|创建|一个|build|create|make)\s*)*({aliases})(?![a-z])(?:的)?", "材料")
        if marker is None:
            raise ValueError("请明确材料，例如“构建Si金刚石体相，晶格常数5.43Å”")
        material, crystal = _MATERIALS[marker[1].lower()]
        values = {}
        for field in ("a", "c", "u"):
            prefix = rf"(?<![a-z]){field}\s*="
            if field == "a":
                prefix += r"|晶格常数\s*[=:：]?"
            match = take(rf"(?:{prefix})\s*({_NUMBER})\s*{_UNIT}", f"晶格参数{field}")
            values[field] = float(match[1]) if match else None
        if values["a"] is None:
            if material != "Si":
                raise ValueError(f"{material}必须显式给出a=晶格常数；纤锌矿还需c=和u=")
            values["a"] = 5.43
            assumptions.append("未指定Si晶格常数，采用5.43Å未优化初始值；不是已验证的平衡晶格常数")
        crystal_token = take(r"diamond|zincblende|wurtzite|金刚石|闪锌矿|纤锌矿", "晶型")
        crystal_names = {"diamond": "diamond", "金刚石": "diamond", "zincblende": "zincblende",
                         "闪锌矿": "zincblende", "wurtzite": "wurtzite", "纤锌矿": "wurtzite"}
        if crystal_token and crystal_names[crystal_token[0].lower()] != crystal:
            raise ValueError("该材料的指定晶型不在当前有限建模范围内，不能自动替换")
        if crystal_token is None:
            assumptions.append(f"使用当前支持的{material} {crystal}晶型；其他多型需单独建模")
        if crystal == "wurtzite" and (values["c"] is None or values["u"] is None):
            raise ValueError("纤锌矿必须显式给出a=、c=、u=，程序不会猜测内部坐标")
        primitive = take(r"primitive|原胞", "原胞选择")
        discard(r"bulk|体相|晶体|cubic|常规胞|立方|理想|未重构|unreconstructed|ideal|结构")
        recipe = {"kind": "bulk", "material": material, "crystal": crystal,
                  "a_angstrom": values["a"], "c_angstrom": values["c"], "u": values["u"],
                  "repeat": [1, 1, 1], "cubic": crystal != "wurtzite" and primitive is None}

    # A cut is explicit: equivalent crystallographic layers are not atom planes.
    surface = bool(re.search(r"表面|slab|劈裂|切割|切面", working, re.I))
    if surface:
        miller = take(r"(?:沿\s*)?\(\s*([+-]?[0-3])\s*[, ]?\s*([+-]?[0-3])\s*[, ]?\s*([+-]?[0-3])\s*\)", "Miller指数")
        if miller is None:
            miller = take(r"(?<!\d)([01])([01])([01])(?!\d)", "Miller指数")
        if miller is None:
            raise ValueError("切面需要明确Miller指数，例如(111)")
        layers = take(_EQUIVALENT_LAYERS, "等价晶面层数")
        if layers is None:
            raise ValueError("通用切面请明确“6个晶面层”；等价晶面层不等于原子平面数")
        vacuum = take(rf"(?:vacuum|(?:总)?真空(?:间隙|层)?)\s*[=:：]?\s*({_NUMBER})\s*{_UNIT}", "总真空间隙")
        gap = float(vacuum[1]) if vacuum else 15.0
        if vacuum is None:
            assumptions.append("未指定总真空间隙，采用15Å；上下两侧各留一半")
        operations.append((miller.start(), {"op": "cleave", "miller": [int(miller[i]) for i in (1, 2, 3)],
            "layers": int(layers[1] or layers[2]), "vacuum_gap_angstrom": gap}))
        discard(r"(?:的)?(?:表面|slab|劈裂|切割|切面)|理想|未重构")
        assumptions.append("切面层数采用ASE等价晶面层定义，不等于原子平面数；仅生成理想未重构种子")

    repeat = take(r"(?<![\d.])(\d+)\s*x\s*(\d+)\s*x\s*(\d+)(?![\d.])", "超胞重复次数")
    two_dimensional_repeat = take(r"(?<![\d.x])(\d+)\s*x\s*(\d+)(?![\d.x])", "面内重复次数")
    if repeat and two_dimensional_repeat:
        raise ValueError("超胞重复次数重复或冲突，请只给出一组明确值")
    if two_dimensional_repeat:
        if not surface and not (current is not None and current.pbc == (True, True, False)):
            raise ValueError("二维重复次数只用于表面面内扩胞；体相请写完整的nx×ny×nz")
        operations.append((two_dimensional_repeat.start(), {"op": "supercell", "repeat": [
            int(two_dimensional_repeat[1]), int(two_dimensional_repeat[2]), 1]}))
        assumptions.append("二维重复次数按表面a/b方向解释，非周期法向重复1次")
        discard(r"超胞|supercell|扩成|扩展为|扩胞|重复|扩展成|面内")
    if repeat:
        operations.append((repeat.start(), {"op": "supercell", "repeat": [int(repeat[i]) for i in (1, 2, 3)]}))
        discard(r"超胞|supercell|扩成|扩展为|扩胞|重复|扩展成")

    # Selectors are deliberately small and preserve 1-based display numbering.
    patterns = (
        (rf"(?:将|把)?\s*({_SELECTOR})\s*(?:替换为|替换成|置换为|改为)\s*([A-Z][a-z]?)", "substitute"),
        (rf"(?:删除|移除)\s*({_SELECTOR})(?:\s*形成空位)?", "delete"),
        (rf"(解除固定|解冻|释放|固定)\s*({_SELECTOR})", "fix"),
        (rf"(?:将|把)?\s*({_SELECTOR})\s*沿\s*([xyz])\s*(?:方向)?\s*平移\s*({_NUMBER})\s*{_UNIT}", "translate"),
    )
    for pattern, operation in patterns:
        for match in list(re.finditer(pattern, working)):
            if operation == "fix":
                data = {"op": "fix", "selection": _selector(match[2], selected), "fixed": match[1] == "固定"}
            else:
                data = {"op": operation, "selection": _selector(match[1], selected)}
                if operation == "substitute":
                    data["element"] = match[2]
                elif operation == "translate":
                    delta = [0.0, 0.0, 0.0]
                    delta["xyz".index(match[2])] = float(match[3])
                    data["delta_angstrom"] = delta
            operations.append((match.start(), data))
            erase(match)

    strain = take(rf"(?:沿\s*)?([xyzabc])\s*(?:方向)?\s*(?:施加)?\s*({_NUMBER})\s*[%％]\s*应变", "应变")
    if strain:
        axis = strain[1].lower()
        if axis in "xyz" and current is not None:
            if any(abs(current.cell[i][j]) > 1e-8 for i in range(3) for j in range(3) if i != j):
                raise ValueError("非正交或旋转晶胞请用a/b/c指定晶格矢量方向，应变不会猜测为笛卡尔x/y/z")
        if axis in "xyz" and (surface or recipe and not recipe["cubic"]):
            raise ValueError("切面或非立方原胞请用a/b/c指定晶格矢量应变方向")
        percent = [0.0, 0.0, 0.0]
        percent[("xyz" if axis in "xyz" else "abc").index(axis)] = float(strain[2])
        operations.append((strain.start(), {"op": "strain", "percent": percent}))
        assumptions.append("应变按a/b/c晶格矢量缩放，同时按分数坐标移动原子；未执行结构弛豫")

    vacuum = take(rf"(?:将\s*)?(?:vacuum|(?:总)?真空(?:间隙|层)?)\s*(?:设置为|设为|改为|[=:：])?\s*({_NUMBER})\s*{_UNIT}", "总真空间隙")
    if vacuum:
        operations.append((vacuum.start(), {"op": "vacuum", "gap_angstrom": float(vacuum[1])}))
    wrap = take(r"(?:将|把)?\s*(?:(?:所有|全部)原子)?\s*(?:回卷(?:到)?主晶胞|包裹回(?:主)?晶胞|wrap)", "回卷")
    if wrap:
        operations.append((wrap.start(), {"op": "wrap"}))
    discard(r"(?:然后|再|并且|并|请|帮我)")
    if re.sub(r"[\s,，。；:：()=]", "", working):
        raise ValueError("指令包含尚未完整解析的内容；请使用示例语句或连接大模型，程序不会忽略剩余操作")
    ordered = [item for _, item in sorted(operations, key=lambda item: item[0])]
    # A plain bulk repeat is also a legacy-compatible editable recipe.
    if recipe and len(ordered) == 1 and ordered[0]["op"] == "supercell":
        recipe["repeat"] = ordered.pop()["repeat"]
    if current is not None and not ordered:
        raise ValueError("当前结构计划至少需要一个明确操作")
    plan = StructurePlan.model_validate({"source": "current" if current is not None else "recipe",
                                         "recipe": recipe, "operations": ordered})
    return plan, assumptions


def _summary(current: Structure, selected: list[int]) -> dict:
    counts = dict(sorted(Counter(site.symbol for site in current.sites).items()))
    return {"structure_id": current.id, "formula": "".join(k + (str(v) if v != 1 else "") for k, v in counts.items()),
            "atom_count": len(current.sites), "element_counts": counts,
            "cell_angstrom": [list(row) for row in current.cell], "pbc": list(current.pbc),
            "selected_indices": selected}


def _check_recipe_parameters(plan: StructurePlan, question: str) -> list[str]:
    if plan.recipe is None:
        return []
    recipe = plan.recipe
    if re.search(r"原胞|\bprimitive\b", question, re.I) and recipe.cubic:
        raise AIProviderError("模型把用户指定的原胞改成了常规晶胞，未采用计划")
    assumptions = []
    crystal_names = {"diamond": "diamond", "金刚石": "diamond", "zincblende": "zincblende",
                     "闪锌矿": "zincblende", "wurtzite": "wurtzite", "纤锌矿": "wurtzite"}
    specified = [crystal_names[m[0].lower()] for m in re.finditer(
        r"diamond|zincblende|wurtzite|金刚石|闪锌矿|纤锌矿", question, re.I)]
    if any(crystal != recipe.crystal for crystal in specified):
        raise AIProviderError("模型改变了用户要求的晶型；该多型不在当前范围内，未采用计划")
    if not specified:
        label = "3C-SiC闪锌矿" if recipe.material == "SiC" else f"{recipe.material} {recipe.crystal}"
        assumptions.append(f"使用当前支持的{label}晶型；其他多型需要单独建模")
    for field, number in (("a", recipe.a_angstrom), ("c", recipe.c_angstrom), ("u", recipe.u)):
        if number is None:
            continue
        prefix = rf"(?<![a-z]){field}\s*="
        if field == "a":
            prefix += r"|晶格常数\s*[=:：]?"
        matches = list(re.finditer(rf"(?:{prefix})\s*({_NUMBER})", question, re.I))
        if len(matches) > 1:
            raise AIProviderError(f"晶格参数{field}重复，请明确唯一值")
        if matches:
            expected = float(matches[0][1])
        elif recipe.material == "Si" and field == "a":
            expected = 5.43
            assumptions.append("未指定Si晶格常数，采用5.43Å未优化初始值；不能视为平衡晶格常数")
        else:
            raise AIProviderError("非Si材料的a及纤锌矿c/u必须由用户显式给出，模型不得补全")
        if not math.isclose(number, expected, rel_tol=1e-10, abs_tol=1e-10):
            raise AIProviderError("模型改变了用户明示晶格参数或Si默认初始值，未采用计划")
    # Longest material names win: 碳化硅 is SiC, never a license to build Si or C.
    # Single-element Chinese aliases cannot be taken out of unsupported compound
    # names such as 二氧化硅; an internal-coordinate c= is not elemental carbon.
    alternatives = [rf"(?<!化){alias}(?!化)" if alias in {"硅", "锗", "碳"} else re.escape(alias)
                    for alias in sorted(_MATERIALS, key=len, reverse=True)]
    mentioned = [m[0].lower() for m in re.finditer(r"(?<![a-z])(?:" + "|".join(alternatives) + r")(?![a-z0-9])", question, re.I)
                 if not (m[0].lower() == "c" and re.match(r"\s*=", question[m.end():]))]
    if not mentioned or _MATERIALS[mentioned[0]][0] != recipe.material:
        raise AIProviderError("模型所用材料与用户明确的新建材料不一致，未采用计划")
    return assumptions


def _canonical(plan: StructurePlan) -> dict:
    value = plan.model_dump(mode="json")
    # These two representations mean exactly the same bulk repeat, before any
    # cut or site operation. No commuting/reordering of other operations occurs.
    if (value["source"] == "recipe" and value["recipe"]["kind"] == "bulk"
            and value["operations"] and value["operations"][0]["op"] == "supercell"):
        repeat = value["operations"].pop(0)["repeat"]
        value["recipe"]["repeat"] = [a * b for a, b in zip(value["recipe"]["repeat"], repeat)]
    return value


_NEGATION = (r"(?:不要|禁止|无需|不需要|不需|勿|别|不允许|不能|不可|避免|"
             r"不(?=删除|删|移除|制作|创建|做|进行|固定|替换|置换|设置|切割|扩胞|拉伸|压缩)|"
             r"(?<![a-z])(?:must\s+not|do\s+not|don't|without|never|no)\b)")


def _affirmative_requirements(question: str) -> str:
    """Keep negative constraints out of required-operation/geometry extraction.

    The full instruction is still sent to the model and recorded as provenance.
    Masking preserves offsets; actual operations remain checked against the full
    negative clauses. Ambiguous combined positive/negative clauses stay strict.
    """
    return re.sub(rf"{_NEGATION}[^,，。；;\n]*", lambda match: " " * len(match[0]), question, flags=re.I)


def _check_vacancy_target(question: str, selected: list[int]) -> None:
    """A vacancy is a delete request, never permission to choose a site."""
    for clause in re.split(r"[,，。；;\n]|然后|并且|并|再", _affirmative_requirements(question)):
        if not re.search(r"空位|vacanc", clause, re.I):
            continue
        numbered = re.search(r"第\s*\d+\s*个?\s*(?:原子|位点)|(?:atom|site|index|indices)\s*#?\s*\d+", clause, re.I)
        selection = bool(selected) and re.search(r"所选|选中|selected", clause, re.I)
        explicit_group = re.search(r"(?:所有|全部)(?:的)?(?:[A-Z][a-z]?\s*)?原子|(?:顶部|底部|上部|下部)\s*\d+\s*层", clause)
        if not (numbered or selection or explicit_group):
            raise ValueError("空位操作需要明确原子编号或选中范围，例如“删除第1个原子形成空位”；不会由模型任意挑选位置")


def _explicit_cloud_geometry(question: str, current: Structure | None = None) -> dict:
    """Extract independently checkable values even outside the offline grammar.

    This is deliberately not a second generative parser. Numeric qualifiers
    remain binding when surrounding prose needs an LLM. Unknown surface-layer
    meanings and ambiguous repetitions require clarification before a request.
    """
    text = _affirmative_requirements(question).replace("（", "(").replace("）", ")").replace("×", "x").replace("*", "x").replace("−", "-")
    result = {"miller": [], "layers": [], "vacuum": [], "repeat": [], "order": []}
    surface = bool(re.search(r"表面|切面|切割|劈裂|slab|surface|cleav", text, re.I))
    working = text
    miller_positions = []
    for match in re.finditer(r"\(\s*([+-]?[0-9])\s*[, ]?\s*([+-]?[0-9])\s*[, ]?\s*([+-]?[0-9])\s*\)", text):
        if surface:
            miller_positions.append((match.start(), [int(match[i]) for i in (1, 2, 3)]))
            result["order"].append((match.start(), "cleave"))
            working = working[:match.start()] + " " * len(match[0]) + working[match.end():]
    if surface:
        for match in re.finditer(r"(?<![\d.])([01])([01])([01])(?![\d.])", working):
            miller_positions.append((match.start(), [int(match[i]) for i in (1, 2, 3)]))
            result["order"].append((match.start(), "cleave"))
        result["miller"] = [indices for _, indices in sorted(miller_positions)]
        for match in re.finditer(_EQUIVALENT_LAYERS, text, re.I):
            result["layers"].append(int(match[1] or match[2]))
        if not result["miller"] or not result["layers"]:
            raise ValueError("表面指令尚不明确，请给出Miller指数和等价晶面层数，例如“(001)表面，6个晶面层”；原子平面数不能自动当作等价层")
        if len(result["miller"]) != len(result["layers"]):
            raise ValueError("晶面指数或层数重复、冲突；每次切面需分别给出一组指数和等价层数")
        from matwork.science.modeling import CleaveOperation
        for miller, layers in zip(result["miller"], result["layers"]):
            CleaveOperation(op="cleave", miller=miller, layers=layers, vacuum_gap_angstrom=15.0)
    vacuum_pattern = rf"(?:vacuum|(?:总)?真空(?:间隙|层)?)\s*(?:设置为|设为|改为|为|是|[=:：])?\s*({_NUMBER})\s*{_UNIT}"
    for match in re.finditer(vacuum_pattern, text, re.I):
        number = float(match[1])
        if not 2 <= number <= 100:
            raise ValueError("总真空间隙须在2至100Å之间")
        result["vacuum"].append(number)
    if surface and not result["vacuum"]:
        raise ValueError("此表面指令未完整解析，请明确总真空间隙，例如“总真空20Å”，再生成计划")
    working = text
    repeat_pattern = r"(?<![\d.x])([+-]?\d+)\s*x\s*([+-]?\d+)\s*x\s*([+-]?\d+)(?![\d.x])"
    repeats = []
    for match in re.finditer(repeat_pattern, text, re.I):
        repeats.append((match.start(), [int(match[i]) for i in (1, 2, 3)]))
        working = working[:match.start()] + " " * len(match[0]) + working[match.end():]
    for match in re.finditer(r"(?<![\d.x])([+-]?\d+)\s*x\s*([+-]?\d+)(?![\d.x])", working, re.I):
        if not surface and not (current is not None and current.pbc == (True, True, False)):
            raise ValueError("未完整解析的二维重复只能用于表面；体相请明确三个方向的重复次数")
        repeats.append((match.start(), [int(match[1]), int(match[2]), 1]))
    for position, repeat in sorted(repeats):
        if any(not 1 <= n <= 40 for n in repeat):
            raise ValueError("每个方向重复次数须为1至40的整数")
        if repeat != [1, 1, 1]:
            result["repeat"].append(repeat)
            result["order"].append((position, "supercell"))
    result["order"] = [op for _, op in sorted(result["order"])]
    return result


def _check_explicit_cloud_geometry(plan: StructurePlan, expected: dict) -> None:
    cuts = [op for op in plan.operations if op.op == "cleave"]
    if [op.miller for op in cuts] != expected["miller"]:
        raise AIProviderError("模型改变或遗漏了显式Miller指数，未采用计划")
    if [op.layers for op in cuts] != expected["layers"]:
        raise AIProviderError("模型改变或遗漏了等价晶面层数，未采用计划")
    vacuum = [op.vacuum_gap_angstrom if op.op == "cleave" else op.gap_angstrom
              for op in plan.operations if op.op in {"cleave", "vacuum"}]
    if vacuum != expected["vacuum"]:
        raise AIProviderError("模型改变、遗漏或加入了总真空间隙，未采用计划")
    repeat, order = [], []
    if plan.recipe is not None and plan.recipe.repeat != [1, 1, 1]:
        repeat.append(plan.recipe.repeat)
        order.append("supercell")
    for op in plan.operations:
        if op.op == "cleave":
            order.append("cleave")
        elif op.op == "supercell" and op.repeat != [1, 1, 1]:
            repeat.append(op.repeat)
            order.append("supercell")
    if repeat != expected["repeat"]:
        raise AIProviderError("模型改变、遗漏或加入了超胞重复次数，未采用计划")
    if order != expected["order"]:
        raise AIProviderError("模型改变了切面与扩胞的先后顺序，未采用计划；请拆成明确步骤")


def _check_cloud_intent(plan: StructurePlan, question: str, current: Structure | None, selected: list[int],
                        recognized: StructurePlan | None) -> None:
    expected_source = "current" if current is not None else "recipe"
    if current is None and plan.source == "definition":
        if not re.search(r"自定义|空间群|space\s*group|fractional", question, re.I):
            raise AIProviderError("自定义晶体需要明确的空间群或基元建模要求")
        expected_source = "definition"
    if plan.source != expected_source:
        raise AIProviderError("模型改变了新建/当前结构模式，未采用计划")
    if plan.source == "current" and not plan.operations:
        raise AIProviderError("模型未返回任何当前结构操作，未创建空版本")
    if recognized is not None and _canonical(plan) != _canonical(recognized):
        raise AIProviderError("模型改变或遗漏了已明确解析的操作、选择范围或参数，未采用计划")
    # For phrasing outside the deterministic grammar, never let a provider add a
    # damaging or unrelated operation merely because it is schema-valid.
    verbs = {"substitute": r"替换|置换|改为|掺杂|substitut|replac|dop",
        "delete": r"删除|移除|空位|delet|remov|vacanc", "translate": r"平移|移动|translat|move",
        "strain": r"应变|拉伸|压缩|strain|stretch|compress", "vacuum": r"真空|vacuum",
        "wrap": r"回卷|包裹|折回|wrap", "fix": r"固定|解冻|释放|fix|freez|unfreez",
        "supercell": r"超胞|扩成|扩胞|重复|supercell|repeat|\d\s*[x×*]\s*\d",
        "cleave": r"表面|切面|切割|劈裂|slab|surface|cleav",
        "add_atom": r"添加|放置|加入|放一个|add|place|吸附",
        "rotate": r"旋转|转动|rotate", "copy_atoms": r"复制|copy|duplicate",
        "set_position": r"坐标|定位|position|coordinate", "set_cell": r"晶胞|晶格|cell|lattice"}
    actual = {operation.op for operation in plan.operations}
    if plan.recipe is not None:
        if plan.recipe.repeat != [1, 1, 1]:
            actual.add("supercell")
        if plan.recipe.kind == "si001_slab":
            actual.update({"cleave", "vacuum"})
            if plan.recipe.central_fixed_planes:
                actual.add("fix")
    if "cleave" in actual:
        actual.add("vacuum")
    required = {"substitute": r"替换|置换|掺杂|substitut|replac|dop", "delete": r"删除|移除|空位|delet|remov|vacanc",
        "translate": r"平移|translat", "strain": r"应变|strain", "vacuum": r"真空|vacuum",
        "wrap": r"回卷|包裹回|wrap", "fix": r"固定|解冻|fix|freez", "supercell": verbs["supercell"],
        "cleave": verbs["cleave"]}
    required.update({name: verbs[name] for name in ("rotate", "copy_atoms")})
    positive_question = _affirmative_requirements(question)
    for operation, pattern in required.items():
        if re.search(pattern, positive_question, re.I) and operation not in actual:
            raise AIProviderError("模型遗漏了指令明确要求的结构操作，未采用计划")
    numbered_after_topology_change = False
    for operation in plan.operations:
        if not re.search(verbs[operation.op], question, re.I):
            raise AIProviderError("模型加入了指令中没有要求的结构操作，未采用计划")
        if re.search(rf"{_NEGATION}(?:(?![,，。；;\n]).){{0,180}}(?:{verbs[operation.op]})", question, re.I):
            raise AIProviderError("指令包含否定的操作要求，请拆成明确的正向步骤后再生成")
        selector = getattr(operation, "selection", None)
        if selector is not None and selector.mode == "indices":
            explicit = {int(n) for n in re.findall(r"第\s*(\d+)\s*个?\s*(?:原子|位点)", question)}
            if re.search(r"所选|选中|selected", question, re.I):
                explicit.update(selected)
            # English index lists are useful for custom/local model workflows.
            for match in re.finditer(r"(?:atom|site|index|indices)\s*#?\s*(\d+)", question, re.I):
                explicit.add(int(match[1]))
            if not set(selector.indices or []) <= explicit:
                raise AIProviderError("模型选择了用户未明确指定的原子编号，请明确位点或先选中原子")
            if numbered_after_topology_change and re.search(r"所选|选中|selected", question, re.I):
                raise AIProviderError("删除或切面后原编号会变化，请先接受该步骤，再选择原子继续操作")
        if selector is not None and selector.mode == "all" and not re.search(r"所有|全部|\ball\b", question, re.I):
            raise AIProviderError("模型选择了全部原子，但用户未明确要求全部；请确认范围")
        if selector is not None and selector.mode in {"top", "bottom"}:
            direction = r"顶部|上部|顶层|上层|\btop\b" if selector.mode == "top" else r"底部|下部|底层|下层|\bbottom\b"
            if not re.search(direction, question, re.I):
                raise AIProviderError("模型改变了顶部/底部选择方向，请明确所需原子层")
        if selector is not None and selector.mode == "element":
            if not re.search(rf"(?<![A-Za-z]){re.escape(selector.element)}\s*(?:原子|位点|atoms?|sites?)", question, re.I):
                raise AIProviderError("按元素选择原子需要明确元素范围，例如“所有Si原子”")
        if operation.op in {"delete", "cleave"}:
            numbered_after_topology_change = True


def _check_selected_chain(plan: StructurePlan, question: str) -> None:
    """A display selection belongs to the input snapshot, never a later index."""
    if not re.search(r"所选|选中|selected", question, re.I):
        return
    changed_numbering = False
    for operation in plan.operations:
        selection = getattr(operation, "selection", None)
        if changed_numbering and selection is not None and selection.mode == "indices":
            raise ValueError("删除或切面后原编号会变化，请先接受该步骤，再选择原子继续操作")
        if operation.op in {"delete", "cleave"}:
            changed_numbering = True


def _check_strain_frame(plan: StructurePlan, question: str, current: Structure | None) -> None:
    """Cartesian wording cannot silently become a non-Cartesian lattice strain."""
    axis = r"(?:沿\s*[xyz]\s*(?:方向)?|[xyz]\s*方向|(?:along|in)\s+[xyz]\b|[xyz]\s+(?:axis|direction)\b)"
    strain = r"(?:应变|拉伸|压缩|strain|stretch|compress)"
    # Bind the axis to its strain clause. An earlier Cartesian translation is
    # valid even when a later strain uses a non-Cartesian lattice direction.
    between = r"(?:(?!平移|移动|translat|move|[,，。；;\n]).){0,40}?"
    if not re.search(rf"{axis}{between}{strain}|{strain}{between}{axis}", question, re.I):
        return
    if current is not None:
        aligned = all(abs(current.cell[i][j]) <= 1e-8 for i in range(3) for j in range(3) if i != j)
    else:
        aligned = bool(plan.recipe is not None and plan.recipe.kind == "bulk" and plan.recipe.cubic
                       and plan.recipe.crystal != "wurtzite")
    for operation in plan.operations:
        if operation.op == "cleave":
            aligned = False
        if operation.op == "strain" and not aligned:
            raise ValueError("非正交、旋转晶胞或切面后的应变请明确使用a/b/c晶格矢量方向，不能将笛卡尔x/y/z静默替代")


def propose_modeling(question: str, *, current: Structure | None = None, selected_indices=None,
                     client: AIClient | None = None, cancel_event=None) -> ModelingProposal:
    question = _question(question)
    _check_miller_notation(question)
    _check_cancel(cancel_event)
    if (current is None and re.search(r"原胞|\bprimitive\b", question, re.I)
            and re.search(r"表面|切面|劈裂|slab|surface|cleav", question, re.I)
            and not re.search(r"GaN|AlN|氮化镓|氮化铝", question, re.I)):
        raise ValueError("切面需要常规晶胞；不能把指定原胞或其指标静默替换为常规Miller表面")
    if re.search(_UNSUPPORTED_CONDITIONS, question, re.I):
        raise ValueError("当前几何计划不能表达指定终止、111A/B、温度、电场、电荷态或自旋；请单独处理这些条件，不能将它们静默忽略")
    if re.search(r"(?<![a-z])(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+|(?<![a-z])(?:nan|[+-]?inf(?:inity)?)(?![a-z])", question, re.I):
        raise ValueError("当前有限建模指令请使用有限十进制数值；请将科学计数法展开，NaN和无穷大不能作为参数")
    if current is not None:
        current = Structure.model_validate(current.model_dump())
    selected = _selected_indices(selected_indices, current)
    _check_vacancy_target(question, selected)
    recognized, assumptions, parse_error = None, [], None
    try:
        recognized, assumptions = _rule_plan(question, current, selected)
    except ValueError as exc:
        parse_error = exc
    _check_cancel(cancel_event)
    if client is None:
        if recognized is None:
            raise parse_error
        plan, mode, model = recognized, "deterministic_rule", None
        warnings = ["未调用AI服务；此结果由完整匹配的有限离线规则生成。"]
    else:
        explicit_geometry = _explicit_cloud_geometry(question, current) if recognized is None else None
        payload = {"question": question, "required_source": "current" if current is not None else "recipe",
            "requirements": "只生成schema内的操作计划；不支持的操作必须refusal，不得悄悄忽略。"
                "编辑时source必须为current。新建时通常为recipe；用户明确要求自定义晶体或空间群时可为definition。"
                "definition须列出空间群、晶胞参数和不等价原子分数坐标，来源不足的数值必须在assumptions披露。"
                "recipe新建材料只允许schema所列晶型；Si未指定a可用5.43Å并披露，"
                "其他材料a及纤锌矿c/u必须逐项取自用户明示值，禁止猜测。用户晶格参数不可改写。"
                "cleave.layers是ASE等价晶面层，不是原子平面；vacuum都是两侧合计的总周期镜像间隙。"
                "只生成理想未重构几何种子；禁止吸附、钝化、重构、器件界面和任意代码。"
                "位点indices从1开始，只用用户明确编号或selected_indices，不得擅自选择缺陷位置。"
                "top/bottom是沿表面法向的原子层；strain.percent沿a/b/c缩放而非任意笛卡尔方向。"
                "若有recognized_plan，必须完整保持其操作顺序、参数和选择范围。"}
        scopes = {"question"}
        if current is not None:
            payload["structure_summary"] = _summary(current, selected)
            scopes.add("structure_summary")
        if recognized is not None:
            payload["recognized_plan"] = recognized.model_dump(mode="json")
        response = client.generate_json("structure_plan", payload, _PlanResponse, scopes=scopes, cancel_event=cancel_event)
        _check_cancel(cancel_event)
        value = _PlanResponse.model_validate(response.value.model_dump())
        if value.plan is None:
            raise AIProviderError("模型未能生成支持范围内的计划：" + str(value.refusal))
        plan = StructurePlan.model_validate(value.plan.model_dump())
        _check_cloud_intent(plan, question, current, selected, recognized)
        if explicit_geometry is not None and plan.source != "definition":
            _check_explicit_cloud_geometry(plan, explicit_geometry)
        assumptions = list(dict.fromkeys([*assumptions, *value.assumptions, *_check_recipe_parameters(plan, question)]))
        mode, model = response.provider, response.model
        warnings = ["已调用当前AI连接；模型只生成待审阅计划，原子坐标由本地确定性建模器生成。"]
        if recognized is None:
            warnings.append("此表述超出离线语法，模型语义需人工核对；schema校验不能证明其完整理解了指令。")
    warnings.append("所有结果均为未优化初始结构；几何检查不等于能量、电子态或稳定性验证。")
    _check_selected_chain(plan, question)
    _check_strain_frame(plan, question, current)
    if len(plan.operations) > 1 and any(getattr(op, "selection", None) is not None for op in plan.operations):
        warnings.append("多步计划按顺序执行；显式原子编号指该步骤开始时的列表编号，删除会使后续编号前移。")
    if any(op.op == "cleave" for op in plan.operations):
        warnings.append("Miller指数相对于输入晶胞；等价晶面层数与原子平面数不同，极性表面还需独立检查终止和偶极。")
    if any(op.op in {"substitute", "delete"} for op in plan.operations):
        warnings.append("替位/空位只改变几何和元素；缺陷电荷、自旋及赝势须另行设置和验证。")
    _check_cancel(cancel_event)
    return ModelingProposal(question=question, plan=plan, assumptions=assumptions, warnings=warnings,
        mode=mode, model=model, current_structure_id=current.id if current is not None else None,
        current_fingerprint=structure_fingerprint(current) if current is not None else None)
