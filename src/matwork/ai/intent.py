"""Reviewable interpretation of everyday scientific requests.

This layer rewrites language, never atoms or calculation parameters. The original
request is retained exactly; material, quantities, geometric roles and known
operation polarity are checked independently of a provider. Ambiguity is kept as
questions for a person, not resolved by inventing numerical defaults. The finite
modeling/research workflows still validate the explicitly accepted request.
"""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from functools import reduce
from math import gcd
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from matwork.ai.connections import AIClient, _check_cancel
from matwork.ai.provider import AIProviderError
from matwork.models import Structure

Purpose = Literal["modeling", "research"]
ShortText = Annotated[str, Field(min_length=1, max_length=600)]
OptionText = Annotated[str, Field(min_length=1, max_length=240)]
_MAX_QUESTION = 2000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class TermMapping(_Strict):
    original: str = Field(min_length=1, max_length=240)
    professional: str = Field(min_length=1, max_length=300)
    explanation: str = Field(default="术语规范化；需结合原意确认", max_length=600)


class ClarificationQuestion(_Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")
    question: str = Field(min_length=1, max_length=600)
    options: list[OptionText] = Field(default_factory=list, max_length=6)
    required: bool = True


class _IntentResponse(_Strict):
    professional_question: str = Field(min_length=1, max_length=_MAX_QUESTION)
    summary: str = Field(min_length=1, max_length=800)
    term_mappings: list[TermMapping] = Field(default_factory=list, max_length=20)
    assumptions: list[ShortText] = Field(default_factory=list, max_length=12)
    clarification_questions: list[ClarificationQuestion] = Field(default_factory=list, max_length=6)
    unresolved: list[ShortText] = Field(default_factory=list, max_length=12)
    research_terms: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(default_factory=list, max_length=12)

    @field_validator("professional_question", "summary")
    @classmethod
    def visible_text(cls, value: str) -> str:
        if not value.strip() or "\0" in value or any(ord(c) < 32 and c not in "\n\t\r" for c in value):
            raise ValueError("解释文本不能为空或包含控制字符")
        return value.strip()

    @model_validator(mode="after")
    def unique_question_ids(self):
        ids = [q.id for q in self.clarification_questions]
        if len(ids) != len(set(ids)):
            raise ValueError("澄清问题标识不能重复")
        return self


class IntentInterpretation(_IntentResponse):
    original_question: str = Field(min_length=1, max_length=_MAX_QUESTION)
    purpose: Purpose = "modeling"
    needs_confirmation: bool = True
    warnings: list[ShortText] = Field(default_factory=list, max_length=16)
    mode: str = Field(min_length=1, max_length=100)
    model: str | None = Field(default=None, max_length=200)
    automatic_execution: Literal[False] = False


_MATERIALS = {
    "砷化镓": "GaAs", "gallium arsenide": "GaAs", "gaas": "GaAs",
    "氮化镓": "GaN", "gallium nitride": "GaN", "gan": "GaN",
    "砷化铝": "AlAs", "aluminium arsenide": "AlAs", "aluminum arsenide": "AlAs", "alas": "AlAs",
    "磷化铟": "InP", "indium phosphide": "InP", "inp": "InP",
    "氮化铝": "AlN", "aluminium nitride": "AlN", "aluminum nitride": "AlN", "aln": "AlN",
    "碳化硅": "SiC", "silicon carbide": "SiC", "sic": "SiC",
    "silicon": "Si", "硅": "Si", "si": "Si",
    "germanium": "Ge", "锗": "Ge", "ge": "Ge",
    "carbon": "C", "碳": "C",
}
_ALIASES = re.compile("|".join(
    rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])" if name.isascii() else re.escape(name)
    for name in sorted(_MATERIALS, key=len, reverse=True)), re.I)
_CHEMICAL = re.compile(r"(?<![A-Za-z])(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?){2,}(?![A-Za-z])")
_DIGITS = {char: str(index) for index, char in enumerate("零一二三四五六七八九")}
_DIGITS.update({"〇": "0", "两": "2"})
_CN = r"[零〇一二两三四五六七八九十百千]+(?:点[零〇一二两三四五六七八九]+)?"
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_LENGTH = r"(?:angstroms?|Å|å|埃|nanomet(?:er|re)s?|nm|纳米|picomet(?:er|re)s?|pm|皮米)"
_QUANTITY = re.compile(rf"({_NUMBER})\s*({_LENGTH}|eV|Ry|K|℃|°C|GPa|MPa|Pa|fs|ps|%|％)?", re.I)
# Shared by the finite plan, clarification form and research parameter locks.
# These two capture groups always describe ASE equivalent crystallographic
# layers. Bare Chinese '层' and explicit atomic planes remain separate meanings.
_EQUIVALENT_LAYERS = (
    r"(?<![\d.eE+-])([+-]?\d+)\s*(?:个)?\s*(?:ASE\s*)?(?:等价晶面层|晶面层|等价层)|"
    r"(?:\b(?:ase_)?layers?|(?:ASE\s*)?(?:等价晶面层数|晶面层数|等价层数))\s*[=:：]?\s*([+-]?\d+)(?![\d.eE])"
)
_ATOMIC_LAYER_WORDS = r"原子平面|原子层|atomic[ _]+(?:planes?|layers?)"
_LAYER_VALUES = (rf"{_EQUIVALENT_LAYERS}|(?<![\d.eE+-])([+-]?\d+)\s*(?:个)?\s*(?:原子平面|原子层|层)|"
                 r"(?:atomic_planes|原子平面数|原子层数|层数)\s*[=:：]?\s*([+-]?\d+)(?![\d.eE])")
_NEGATIVE = re.compile(r"不要|不许|禁止|避免|不能|无需|不需要|不做|不进行|别|不(?=删除|删|固定|改变|重构|添加|插入|掺杂|旋转|吸附|钝化|弛豫)|未重构|未优化|无重构|(?<![A-Za-z])(?:no|not|without|unreconstructed|unrelaxed)\b", re.I)
_OPERATIONS = {
    "surface": r"表面|薄片|薄膜|薄薄的(?:一)?片|slab|surface",
    "supercell": r"超胞|扩胞|supercell|铺|复制|重复|扩成|扩展|大一些|大一点|大点|放大|(?:\d+|[一二两三四五六七八九十]+)\s*[x×*乘]\s*(?:\d+|[一二两三四五六七八九十]+)|横向.*纵向.*各.*份",
    "vacuum": r"真空|vacuum|空隙|间隙",
    "delete": r"删除|删掉|删去|删|移除|去掉|拿掉|remove|delet|vacanc|空位",
    "substitute": r"替换|置换|掺杂|换成|换为|substitut|dop(?:e|ing)",
    "fix": r"(?<!解除)(?<!取消)固定|fix(?:ed)?|freeze|锁住|钉住",
    "unfix": r"解除固定|取消固定|unfix|unfreeze",
    "strain": r"应变|拉伸|压缩|strain|stretch",
    "translate": r"平移|挪动|移动|translat",
    "adsorb": r"吸附|adsorb|adsorption",
    "passivate": r"钝化|passivat",
    "reconstruct": r"重构|reconstruct",
    "heterostructure": r"异质结|异质界面|异质结构|heterostruct|heterojunction",
    "rotate": r"旋转|转动|rotat",
    "relax": r"弛豫|能量优化|结构优化|松弛|稳定一点|稳定些|relax",
    "spin": r"自旋|磁性|spin|magnet",
    "charge": r"带电|电荷态|charge",
    "field": r"电场|electric\s+field",
    "termination": r"终止|termination|terminated|111\)?\s*[AB](?![a-z])",
    "insert_atoms": r"添加原子|插入原子|增加原子|加(?:一|几|多)?个?原子|add\s+atoms?|insert\s+atoms?",
    "amorphous": r"非晶|无定形|amorphous",
    "nanotube": r"纳米管|nanotube",
    "polymer": r"聚合物|polymer",
    "center": r"居中|移到中间|放到中间|cent(?:er|re)",
    "cutoff": r"截断能|cutoff|ecutwfc|ecutrho",
    "kpoints": r"k\s*点|k[-\s]?points?|k[-\s]?mesh",
    "functional": r"泛函|functional",
    "pseudopotential": r"赝势|pseudopotential",
}
_UNSUPPORTED = {"adsorb", "passivate", "reconstruct", "heterostructure", "rotate", "spin", "charge", "field", "termination", "insert_atoms", "amorphous", "nanotube", "polymer"}


def _input(question: str) -> str:
    if (not isinstance(question, str) or not question.strip() or len(question) > _MAX_QUESTION
            or "\0" in question or any(ord(c) < 32 and c not in "\n\r\t" for c in question)):
        raise ValueError("请输入1—2000字符的需求描述")
    return question


def _cn_number(text: str) -> str:
    if "点" in text:
        integer, fraction = text.split("点", 1)
        return _cn_number(integer) + "." + "".join(_DIGITS[c] for c in fraction)
    if all(c in _DIGITS for c in text):
        return "".join(_DIGITS[c] for c in text)
    value = 0
    pending = 0
    for char in text:
        if char in _DIGITS:
            pending = int(_DIGITS[char])
        else:
            value += (pending or 1) * {"十": 10, "百": 100, "千": 1000}[char]
            pending = 0
    return str(value + pending)


def _plain_number(value: Decimal) -> str:
    result = format(value, "f")
    if "." in result:
        result = result.rstrip("0").rstrip(".")
    return result or "0"


def _quantitative_text(text: str) -> str:
    text = text.replace("−", "-").replace("（", "(").replace("）", ")")
    # Indefinite articles are not explicit numerical requirements.
    text = re.sub(r"(?<!第)(?:一个|一块|一片|一份)(?!原子|位点|晶面|等价)(?=[\u4e00-\u9fffA-Z])", "", text)
    text = re.sub(rf"({_CN}|\d+)\s*(?:乘以|乘|[x×*])\s*({_CN}|\d+)(?:\s*(?:乘以|乘|[x×*])\s*({_CN}|\d+))?",
                  lambda m: "×".join(value if value.isascii() else _cn_number(value) for value in m.groups() if value), text)
    text = re.sub(rf"({_CN})(?=\s*(?:{_LENGTH}|层|份|倍|次|个(?:原子|位点|晶面层|等价晶面层|等价层)|%|％|度|K|eV|Ry|fs|ps))",
                  lambda m: _cn_number(m[1]), text, flags=re.I)
    text = re.sub(r"负(?=\d)|正(?=\d)", lambda m: "-" if m[0] == "负" else "+", text)
    # A distributive explicit count is two axis values, not an invented default.
    text = re.sub(rf"(?:横向(?:和|与|、)?纵向|横竖|[xy](?:和|与|、)[xy]方向)\s*(?:都|分别)?各\s*(?:铺|复制|重复)?\s*({_NUMBER})\s*(?:份|倍|次)",
                  lambda m: f"{m[1]}×{m[1]}超胞", text, flags=re.I)
    text = re.sub(rf"(?:横向|沿x方向)\s*(?:铺|复制|重复)?\s*({_NUMBER})\s*(?:份|倍|次)\s*[，,、]?\s*(?:纵向|沿y方向)\s*(?:铺|复制|重复)?\s*({_NUMBER})\s*(?:份|倍|次)",
                  lambda m: f"{m[1]}×{m[2]}超胞", text, flags=re.I)
    text = re.sub(r"\(\s*([+-]?[0-3])\s*[, ]?\s*([+-]?[0-3])\s*[, ]?\s*([+-]?[0-3])\s*\)",
                  lambda m: f"({m[1]},{m[2]},{m[3]})", text)
    return text


def _canonical_unit(unit: str | None) -> tuple[str, Decimal]:
    if not unit:
        return "", Decimal(1)
    lower = unit.lower()
    if lower in {"nm", "纳米"} or lower.startswith("nanomet"):
        return "length", Decimal(10)
    if lower in {"pm", "皮米"} or lower.startswith("picomet"):
        return "length", Decimal("0.01")
    if lower in {"å", "埃"} or lower.startswith("angstrom"):
        return "length", Decimal(1)
    return {"％": "%"}.get(lower, lower), Decimal(1)


def _quantities(text: str) -> Counter:
    result = Counter()
    for match in _QUANTITY.finditer(_quantitative_text(text)):
        unit, scale = _canonical_unit(match[2])
        try:
            value = Decimal(match[1]) * scale
        except InvalidOperation as exc:
            raise AIProviderError("数值无法可靠核对，请明确数字与单位") from exc
        if not value.is_finite() or abs(value) > Decimal("1e30"):
            raise AIProviderError("需求中的数值超出解释范围，请缩小范围并明确单位")
        result[(_plain_number(value), unit)] += 1
    return result


def _materials(text: str) -> set[str]:
    values = {_MATERIALS[m[0].lower()] for m in _ALIASES.finditer(text)}
    # Keep less common explicit formulas as well. Importing atomic_numbers is
    # cheap and does not query a materials database or infer a crystal phase.
    from ase.data import atomic_numbers
    for match in _CHEMICAL.finditer(text):
        if match[0] in {"SCF", "DFT", "DOS", "API", "CIF", "NEB", "BFGS", "PDF", "SVG", "PNG"}:
            continue
        symbols = re.findall(r"[A-Z][a-z]?", match[0])
        if all(symbol in atomic_numbers for symbol in symbols):
            values.add(match[0])
    for match in re.finditer(r"(?<![A-Za-z])([A-Z][a-z]?)(?![A-Za-z])", text):
        symbol = match[1]
        if symbol in {"C", "U"} and re.match(r"\s*[=:：]\s*[+-]?(?:\d|\.)", text[match.end():]):
            # Case-insensitive lattice/internal-coordinate assignments are not
            # an instruction to add elemental carbon or uranium.
            continue
        # Standalone dopants/elements matter as much as bulk chemical formulas.
        # A K after an explicit number is a temperature unit, not potassium.
        unit = symbol in {"K", "Pa", "V"} and re.search(r"[\d.]\s*$", text[:match.start()])
        k_point = symbol == "K" and re.match(r"\s*(?:点|[-\s]?points?|[-\s]?mesh)", text[match.end():], re.I)
        if symbol in atomic_numbers and not unit and not k_point:
            values.add(symbol)
    return values


def _role_values(text: str) -> dict[str, list[tuple[str, ...]]]:
    text = _quantitative_text(text)
    patterns = {
        "a": rf"(?:\ba\s*[=:：]|晶格常数\s*[=:：为是]?)\s*({_NUMBER})\s*({_LENGTH})?",
        "c": rf"\bc\s*[=:：]\s*({_NUMBER})\s*({_LENGTH})?",
        "u": rf"\bu\s*[=:：]\s*({_NUMBER})",
        "vacuum": rf"(?:总)?(?:真空(?:间隙|层)?|vacuum)\s*(?:设为|设置为|为|是|留|[=:：])?\s*({_NUMBER})\s*({_LENGTH})?",
        "layers": _LAYER_VALUES,
        "repeat": r"(?<!\d)(\d+)\s*[x×*]\s*(\d+)(?:\s*[x×*]\s*(\d+))?(?!\d)",
        "miller": (r"\(\s*([+-]?[0-3])\s*[, ]?\s*([+-]?[0-3])\s*[, ]?\s*([+-]?[0-3])\s*\)|"
                   r"(?<![\d.A-Za-z])([01])([01])([01])(?=\s*(?:表面|晶面|slab|surface))"),
        "atom_index": r"第\s*(\d+)\s*个?\s*(?:原子|位点)",
        "percent": rf"({_NUMBER})\s*[%％]",
        "axis": r"(?:沿\s*)?([xyzabc])\s*(?:方向|轴)",
        "side": r"(底部|顶部|中央|中间|底下|上面|最上|最下|top|bottom|central)",
    }
    result = {}
    for name, pattern in patterns.items():
        records = []
        for match in re.finditer(pattern, text, re.I):
            groups = tuple(value for value in match.groups() if value is not None)
            if name in {"a", "c", "vacuum"}:
                _, scale = _canonical_unit(groups[1] if len(groups) > 1 else None)
                groups = (_plain_number(Decimal(groups[0]) * scale),)
            if name == "side":
                groups = ({"底下": "底部", "最下": "底部", "bottom": "底部", "上面": "顶部", "最上": "顶部", "top": "顶部", "中间": "中央", "central": "中央"}.get(groups[0], groups[0]),)
            records.append(groups)
        if records:
            result[name] = records
    return result


def _operation_polarities(text: str) -> dict[str, set[bool]]:
    result: dict[str, set[bool]] = {}
    for key, pattern in _OPERATIONS.items():
        for match in re.finditer(pattern, text, re.I):
            left = re.split(r"[，,。;；\n]|但是|但|同时|然后|再", text[:match.start()])[-1][-24:]
            if key != "reconstruct":
                left = re.sub(r"未重构|无重构|unreconstructed", "", left, flags=re.I)
            if key != "relax":
                left = re.sub(r"未优化|unrelaxed", "", left, flags=re.I)
            negated = bool(_NEGATIVE.search(left + match[0]))
            if key in {"cutoff", "kpoints", "functional", "pseudopotential"}:
                right = re.split(r"[，,。;；\n]", text[match.end():])[0][:20]
                negated = negated or bool(re.search(r"保持|保留|维持|不调整|不修改", left)) or bool(re.search(r"不变|保持原值|保持现值|不调整|不修改", right))
            # '保留全部/所有原子' is a positive description of no deletion.
            result.setdefault(key, set()).add(negated)
    if re.search(r"保留(?:全部|所有)(?:的)?原子|keep\s+all\s+atoms", text, re.I):
        result.setdefault("delete", set()).add(True)
    return result


def _ordered_operations(text: str) -> list[str]:
    ordered = []
    transformations = {"supercell", "delete", "substitute", "fix", "unfix", "strain", "translate", "adsorb", "rotate", "insert_atoms", "center"}
    for clause in re.split(r"[，,。;；\n]|然后|(?<!不)再|接着|随后", text):
        mentions = []
        for operation in transformations:
            for match in re.finditer(_OPERATIONS[operation], clause, re.I):
                if not _NEGATIVE.search(clause[:match.end()]):
                    mentions.append((match.start(), operation))
        clause_order = []
        for _, operation in sorted(mentions):
            if not clause_order or clause_order[-1] != operation:
                clause_order.append(operation)
        ordered.extend(clause_order)
    return ordered


def _check_equivalence(original: str, professional: str, *, purpose: Purpose, context_materials: set[str] | None = None) -> None:
    before_materials, after_materials = _materials(original), _materials(professional)
    if not before_materials.issubset(after_materials) or after_materials - before_materials - (context_materials or set()):
        raise AIProviderError("AI改写改变或补造了材料；原输入保留，请重新整理或手动编辑")
    if _quantities(original) != _quantities(professional):
        raise AIProviderError("AI改写改变、遗漏或补造了数字/单位；未采用该改写，请重试或手动编辑")
    phases = {"diamond": r"金刚石|diamond", "zincblende": r"闪锌矿|zincblende",
              "wurtzite": r"纤锌矿|wurtzite", "graphite": r"石墨|graphite", "rocksalt": r"岩盐|rocksalt"}
    before_phase = {name for name, pattern in phases.items() if re.search(pattern, original, re.I)}
    after_phase = {name for name, pattern in phases.items() if re.search(pattern, professional, re.I)}
    if before_phase and before_phase != after_phase:
        raise AIProviderError("AI改写改变了明确指定的晶型；原输入保留")
    before_roles, after_roles = _role_values(original), _role_values(professional)
    for role, values in before_roles.items():
        if after_roles.get(role) != values:
            raise AIProviderError(f"AI改写改变了明确参数的含义或顺序（{role}）；原输入保留")
    if re.search(_ATOMIC_LAYER_WORDS, original, re.I) and not re.search(_ATOMIC_LAYER_WORDS, professional, re.I):
        raise AIProviderError("AI改写改变了原子层的定义；不能自动替换成等价晶面层")
    if re.search(_EQUIVALENT_LAYERS, original, re.I) and not re.search(_EQUIVALENT_LAYERS, professional, re.I):
        raise AIProviderError("AI改写遗漏了等价晶面层的定义；不能改成原子平面数或含糊层数")
    before_ops, after_ops = _operation_polarities(original), _operation_polarities(professional)
    for operation, polarities in before_ops.items():
        if not polarities.issubset(after_ops.get(operation, set())):
            raise AIProviderError("AI改写遗漏了操作或改变了否定约束；原输入保留，请重新整理")
    for operation, polarities in after_ops.items():
        if operation in before_ops and not polarities.issubset(before_ops[operation]):
            raise AIProviderError("AI改写改变了操作的肯定/否定关系；未采用该改写")
        if operation not in before_ops:
            raise AIProviderError("AI改写新增了未请求的操作或物理条件；原输入保留")
    before_order = _ordered_operations(original)
    after_order = _ordered_operations(professional)
    if before_order and [operation for operation in after_order if operation in before_order] != before_order:
        raise AIProviderError("AI改写改变了结构操作的先后顺序；原输入保留")
    # Unknown negative restrictions cannot be proven equivalent with a finite
    # vocabulary. Require the original clause to remain visible, rather than
    # silently translating a constraint such as '不要太厚' to an arbitrary value.
    for clause in re.split(r"[，,。;；\n]", original):
        if _NEGATIVE.search(clause) and not _operation_polarities(clause):
            if re.sub(r"\s", "", clause.strip()) not in re.sub(r"\s", "", professional):
                raise AIProviderError("AI改写未保留尚未明确解释的否定条件；请保留原句后重试")
    if purpose == "modeling" and re.search(r"(?:已完成|已经完成|已运行|已收敛|已计算|已优化)", professional):
        raise AIProviderError("需求解释不能声称已执行或验证计算")


def _local(question: str, purpose: Purpose) -> _IntentResponse:
    text = question.strip()
    mappings = []

    def replace(pattern: str, replacement, explanation: str, *, flags=0):
        nonlocal text
        def substitution(match):
            target = replacement(match) if callable(replacement) else replacement
            if target != match[0] and len(mappings) < 20:
                mappings.append(TermMapping(original=match[0], professional=target, explanation=explanation))
            return target
        text = re.sub(pattern, substitution, text, flags=flags)

    replace(_ALIASES.pattern, lambda m: _MATERIALS[m[0].lower()], "材料名称与化学式对应，不推定晶型或晶格参数", flags=re.I)
    replace(r"^(?:请|麻烦)?(?:帮我|给我)?\s*(?:弄|搞|做|整|搭)(?:一个|个|一块|块|一片|片)?", "构建", "口语动作改为建模动词")
    replace(r"薄薄的(?:一)?片|薄片|薄膜", "表面", "暂将薄片理解为周期性表面模型；厚度、晶面和边界仍需确认")
    quantitative = _quantitative_text(text)
    if quantitative != text:
        # Explain transformations while keeping exact original text separately.
        mappings.append(TermMapping(original=text[:240], professional=quantitative[:300], explanation="中文数词转数字，横向纵向各重复的明确数量保留为有序超胞倍数"))
        text = quantitative
    replace(rf"({_NUMBER})\s*({_LENGTH})", lambda m: _plain_number(Decimal(m[1]) * _canonical_unit(m[2])[1]) + "Å",
            "长度按确定性比例换算为Å；未改变物理长度", flags=re.I)
    replace(rf"(?:留|加|留出|留下)\s*({_NUMBER})\s*Å\s*(?:的)?(?:真空|空隙|间隙)",
            lambda m: "真空" + m[1] + "Å", "真空参数转为可识别的专业表达")
    replace(r"(?:留|加|留出|留下)(?:一点|一些|点|些)(?:真空|空隙|间隙)", "设置真空", "仅识别真空需求；不猜测大小")
    replace(r"(?:在)?(?:平面上|面内|横向)(?:铺成|铺|重复)?\s*(\d+\s*[x×*]\s*\d+)(?:超胞)?(?!\s*[x×*])",
            lambda m: m[1] + "超胞", "将明确的平面重复次数表达为超胞")
    replace(r"(?:切个|切一片|做个)表面", "构建表面", "保留表面目标")
    text = re.sub(r"(?<=[A-Za-z])的(?=表面|晶体|体相)", "", text)
    text = re.sub(r"[，,]?\s*(?:先给我看看|先让我看看|先预览一下|先看一下|给我看看|谢谢|麻烦了)[。！!]?\s*$", "", text)
    questions = []
    unresolved = []
    if re.search(r"(?:铺|复制|重复)\s*(?:\d+|" + _CN + r")\s*(?:份|倍|次)", text) and not re.search(r"横向|纵向|沿[xyz]|[xyz]方向", text, re.I):
        questions.append(ClarificationQuestion(id="repeat_direction", question="重复的方向尚未明确，请选择或填写完整重复方式。",
            options=["仅沿x方向重复", "仅沿y方向重复", "沿x和y方向分别重复"], required=True))
        unresolved.append("重复方向尚未明确；不能将一份数量自动解释为二维或三维重复。")
    ops = _operation_polarities(text)
    for operation in sorted(_UNSUPPORTED & ops.keys()):
        if False in ops[operation]:
            unresolved.append("保留原请求中的操作/条件：" + operation + "；当前建模器是否支持须在计划阶段核对。")
    if any(len(polarities) > 1 for polarities in ops.values()):
        questions.append(ClarificationQuestion(id="conflicting_operations", question="同一操作同时出现要求执行和禁止执行的描述，请改写为一致要求。",
                                               options=[], required=True))
        unresolved.append("存在相互矛盾的操作约束，尚未替用户选择其一。")
    assumptions = []
    if re.search(r"薄片|薄膜|薄薄的(?:一)?片", question):
        assumptions.append("将薄片/薄膜理解为周期性表面模型；请确认是否实际需要有限尺寸薄片。")
    mappings = [mapping for mapping in mappings if mapping.original in question]
    if text != question.strip() and len(question.strip()) <= 240 and len(text) <= 300:
        mappings.append(TermMapping(original=question.strip(), professional=text, explanation="整句术语整理；原始输入完整保留，数值仅做明确数词/单位换算"))
    return _IntentResponse(professional_question=text, summary="已整理材料名称、常用建模术语和明确的数量；未指定的科学参数仍待确认。" if purpose == "modeling" else "已整理研究主题用词；没有执行联网检索，也没有补造计算参数。",
        term_mappings=mappings[:20], assumptions=assumptions, clarification_questions=questions,
        unresolved=unresolved, research_terms=[text] if purpose == "research" else [])


def interpret_intent(question: str, *, purpose: Purpose = "modeling", current: Structure | None = None,
                     client: AIClient | None = None, cancel_event=None) -> IntentInterpretation:
    """Normalize a request for explicit review, without building or researching.

    A selected client is always used and failures propagate; offline vocabulary
    conversion is used only when ``client`` is explicitly absent. Current
    structure context is limited to composition/count/PBC, and only sent when the
    request refers to it or does not identify another material. AIClient enforces
    the saved connection's scope and network permission before transmission.
    """
    original = _input(question)
    if purpose not in {"modeling", "research"}:
        raise ValueError("需求整理用途须为modeling或research")
    _check_cancel(cancel_event)
    # Bound exponents before decimal formatting: a short 1e999999999 input
    # must never expand into an enormous in-memory string during unit rewriting.
    for match in re.finditer(_NUMBER, original):
        number = Decimal(match[0])
        if not number.is_finite() or abs(number.adjusted()) > 30:
            raise ValueError("需求中的数值超出术语整理范围，请明确适当数量级")
    local = _local(original, purpose)
    if client is None:
        _check_cancel(cancel_event)
        return IntentInterpretation(**local.model_dump(), original_question=original, purpose=purpose,
            needs_confirmation=True, mode="deterministic_terminology", model=None,
            warnings=["未调用AI；仅使用本机有限术语规则。未识别的原文仍保留，请编辑后确认。",
                      "此步骤只整理需求，不生成结构、不提交计算，也不证明参数正确或收敛。"])
    payload = {
        "question": original, "purpose": purpose,
        "local_terminology_candidate": local.professional_question,
        "requirements": (
            "把用户口语、模糊描述整理成专业且自然的中文需求，允许重排句子、去掉礼貌口头语。"
            "输出简洁：professional_question优先采用local_terminology_candidate中已核对的材料、数词和单位表达，"
            "不要重复描述同一数量，不要增加括号中的数字解释；只写可执行需求，词义解释和待确认信息放其他字段。"
            "简单需求的summary、assumptions和unresolved各用简短单句，不扩写背景。"
            "professional_question保留全部操作、先后顺序、材料、晶型、明确数值/单位和否定约束；"
            "未知或未支持操作仍原样保留并放入unresolved，不能删掉或擅自替换。"
            "允许中文数词变阿拉伯数字及严格等值nm/pm转Å；横向纵向各三份可表达3×3超胞，"
            "不能增加未指定的第三维倍数，不得默认补入晶型、晶格常数、层数、晶面、真空大小、温度或其他数值。"
            "肯定操作与否定条件使用逗号分开。不要把原子层改成等价晶面层。"
            "不明确的方向/对象/目标放clarification_questions，options是可选的完整澄清短句，"
            "required只用于改变目标含义的关键问题；晶格/晶面/层数/真空的具体参数由后续参数面板确认。"
            "assumptions只说明词义解释，不能夹带材料参数建议。"
            "term_mappings.original必须是question内原文片段；列出主要口语到术语的对应。"
            "research用途给出不增加新材料、新数值的专业检索词；modeling的research_terms留空。"
            "仅做待审阅解释，不运行工具、检索、建模或计算，不声称已完成这些操作。"
        ),
    }
    scopes = {"question"}
    context_materials = set()
    if current is not None and (not _materials(original) or re.search(r"当前|这个|该结构|现有|所选|选中|这块|这片", original)):
        counts = Counter(site.symbol for site in current.sites)
        formula = "".join(symbol + (str(count) if count > 1 else "") for symbol, count in sorted(counts.items()))
        payload["structure_summary"] = {"formula": formula, "atom_count": len(current.sites),
                                        "element_counts": dict(sorted(counts.items())), "pbc": list(current.pbc)}
        scopes.add("structure_summary")
        from ase.data import atomic_numbers
        divisor = reduce(gcd, counts.values())
        for symbols in (sorted(counts), sorted(counts, key=atomic_numbers.__getitem__)):
            context_materials.add("".join(symbol + (str(counts[symbol] // divisor) if counts[symbol] // divisor > 1 else "") for symbol in symbols))
    result = client.generate_json("intent_normalization", payload, _IntentResponse,
                                  scopes=scopes, cancel_event=cancel_event)
    _check_cancel(cancel_event)
    try:
        value = _IntentResponse.model_validate(result.value.model_dump())
    except (ValidationError, AttributeError, TypeError):
        raise AIProviderError("AI需求解释格式无效；原输入保留，未采用该结果") from None
    _check_equivalence(original, value.professional_question, purpose=purpose, context_materials=context_materials)
    for mapping in value.term_mappings:
        if mapping.original not in original:
            raise AIProviderError("AI术语对照引用了原输入中不存在的文字；未采用该结果")
    for assumption in value.assumptions:
        if (re.search(r"晶格|真空|层数|晶面|k点|截断|温度|自旋|电荷|a\s*=|c\s*=|u\s*=", assumption, re.I)
                and _quantities(assumption) - _quantities(original)):
            raise AIProviderError("AI在词义解释中补造了科学参数；请在参数面板中显式确认数值")
    # Search suggestions may expand synonymous terminology, but not silently add
    # a material, numerical condition or disallowed action to the query.
    if value.research_terms:
        joined = " ".join(value.research_terms)
        if not _materials(joined).issubset(_materials(original) | context_materials):
            raise AIProviderError("AI检索词新增了未请求的材料；请重新整理")
        if _quantities(joined) - _quantities(original):
            raise AIProviderError("AI检索词新增了未请求的数值条件；请重新整理")
    _check_cancel(cancel_event)
    unresolved = list(dict.fromkeys([*local.unresolved, *value.unresolved]))[:12]
    questions = list(local.clarification_questions)
    present = {question.id for question in questions}
    for question in value.clarification_questions:
        if question.id not in present and len(questions) < 6:
            questions.append(question)
    value = value.model_copy(update={"unresolved": unresolved, "clarification_questions": questions})
    warnings = ["AI仅整理表达；请核对专业表述与原意一致后继续。未执行建模、联网检索或计算。"]
    if value.unresolved:
        warnings.append("仍有未解决的条件；确认表达不代表后续建模器已支持这些操作。")
    return IntentInterpretation(**value.model_dump(), original_question=original, purpose=purpose,
                                needs_confirmation=True, warnings=warnings, mode=result.provider, model=result.model)


def resolve_intent(interpretation: IntentInterpretation, *, professional_question: str | None = None,
                   answers: dict[str, str] | None = None) -> str:
    """Resolve an explicitly reviewed edit; this does not execute the result.

    The editable text is a new user choice, so it may intentionally change a
    quantity. Provider-equivalence checks must not override such a choice. Named
    questions still require an explicit answer; free text is allowed alongside
    suggested options. Selected answers are appended visibly as full clauses.
    """
    value = IntentInterpretation.model_validate(interpretation.model_dump())
    text = _input(value.professional_question if professional_question is None else professional_question).strip()
    answers = {} if answers is None else answers
    if not isinstance(answers, dict) or any(not isinstance(key, str) or not isinstance(answer, str) for key, answer in answers.items()):
        raise ValueError("澄清答案须为问题标识到文本的对应")
    ids = {question.id for question in value.clarification_questions}
    if set(answers) - ids:
        raise ValueError("存在不属于本次需求解释的澄清答案")
    selected = []
    for question in value.clarification_questions:
        answer = answers.get(question.id, "").strip()
        if question.required and not answer:
            raise ValueError("请先确认：" + question.question)
        if answer:
            if len(answer) > 600 or "\0" in answer:
                raise ValueError("单条澄清答案须为1—600字符")
            if answer not in text:
                selected.append(answer)
    resolved = "，".join([text, *selected])
    return _input(resolved).strip()
