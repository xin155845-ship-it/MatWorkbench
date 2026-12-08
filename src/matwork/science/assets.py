"""Bounded format/element checks for immutable simulation assets.

These checks establish file identity and basic compatibility, not material
accuracy or a substitute for the engine's complete numerical-data parser.
"""
from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers

_MAX_INSPECTION_BYTES = 64 * 1024 * 1024
_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"


def _text(path: str | Path) -> str:
    source = Path(path)
    if not source.is_file():
        raise ValueError("模型资产文件不存在")
    with source.open("rb") as stream:
        data = stream.read(_MAX_INSPECTION_BYTES + 1)
    if not data or len(data) > _MAX_INSPECTION_BYTES or b"\0" in data:
        raise ValueError("首版UPF/SW检查只支持非空、无NUL且不超过64MiB的文本文件")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("模型资产文本不是UTF-8/ASCII，无法可靠检查内容") from exc


def _finite(token: str) -> float:
    value = float(token.replace("D", "E").replace("d", "e"))
    if not np.isfinite(value):
        raise ValueError("模型参数包含非有限值")
    return value


def _upf(text: str, expected_element: str | None) -> dict:
    match = re.search(r"<PP_HEADER\b([^>]*)>(.*?)</PP_HEADER\s*>|<PP_HEADER\b([^>]*)/>", text, re.S | re.I)
    if not match:
        raise ValueError("文件缺少可识别的UPF PP_HEADER，扩展名不能证明它是赝势")
    attrs = match.group(1) if match.group(1) is not None else match.group(3)
    body = match.group(2) or ""
    pairs = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([\"'])(.*?)\2", attrs, re.S)
    attributes = {key.lower(): html.unescape(value).strip() for key, _, value in pairs}
    if len(attributes) != len(pairs):
        raise ValueError("UPF头属性重复，不能唯一确定元素/模型设置")
    element = attributes.get("element")
    legacy = False
    if not element:
        legacy_match = re.search(r"(?mi)^\s*([A-Z][a-z]?)\s+Element\b", body)
        element = legacy_match.group(1) if legacy_match else None
        legacy = True
        functional = re.search(r'(?mi)^\s*(.*?)\s+Exchange-Correlation\s+functional\s*$', body)
        if functional:
            components = functional.group(1).split()
            if len(components) >= 4:
                attributes['functional'] = ' '.join(components[:4])
        pseudo_type = re.search(r'(?mi)^\s*(NC|US|USPP|PAW)\s+[^\r\n]*pseudopotential', body)
        if pseudo_type:
            attributes['pseudo_type'] = pseudo_type.group(1).upper()
        charge = re.search(r'(?mi)^\s*(' + _NUM + r')\s+Z\s+valence', body)
        if charge:
            attributes['z_valence'] = charge.group(1)
        cutoffs = re.search(r'(?mi)^\s*(' + _NUM + r')\s+(' + _NUM + r')\s+Suggested cutoff for wfc and rho', body)
        if cutoffs:
            attributes['wfc_cutoff'], attributes['rho_cutoff'] = cutoffs.group(1), cutoffs.group(2)
    if not element or element not in atomic_numbers or element == "X":
        raise ValueError("UPF头没有可核实的化学元素")
    if expected_element and element != expected_element:
        raise ValueError(f"赝势元素为{element}，不能映射到{expected_element}")
    for tag in ("PP_MESH", "PP_LOCAL", "PP_RHOATOM"):
        if not re.search(r"<" + tag + r"\b", text):
            raise ValueError(f"UPF缺少基本数据段{tag}；可能不是完整赝势文件")
    report = {"format": "upf", "elements": [element], "element": element,
              "legacy_header": legacy, "validation_scope": "header_element_and_required_section_presence_only",
              "engine_numerical_validation_required": True}
    for key in ("pseudo_type", "relativistic", "functional", "has_so", "is_ultrasoft", "is_paw"):
        if key in attributes:
            report[key] = attributes[key]
    if "z_valence" in attributes:
        charge = _finite(attributes["z_valence"])
        if charge <= 0:
            raise ValueError("首版不支持非正价电子数的特殊赝势")
        report["z_valence"] = charge
    for key in ("wfc_cutoff", "rho_cutoff"):
        if key in attributes:
            if key == "rho_cutoff" and 'ONCVPSP' in attributes.get('generated', '').upper():
                report['ignored_header_rho_cutoff'] = attributes[key]
                continue
            suggested = _finite(attributes[key])
            if suggested > 0:
                report[key + "_ry"] = suggested
    return report


def _sw(text: str, expected_element: str | None) -> dict:
    units = re.findall(r"\bUNITS:\s*([A-Za-z]+)", text)
    if not units or any(unit.lower() != "metal" for unit in units):
        raise ValueError("首版SW协议要求文件头明确声明UNITS: metal；不能从扩展名推断单位")
    tokens = []
    for line in text.splitlines():
        tokens.extend(line.split("#", 1)[0].split())
    if not tokens or len(tokens) % 14:
        raise ValueError("SW数据须按3个元素标签和11个数值参数组成完整记录")
    records = []
    for offset in range(0, len(tokens), 14):
        elements = tokens[offset:offset + 3]
        if any(element not in atomic_numbers or element == "X" for element in elements):
            raise ValueError("SW数据含未知元素标签")
        values = tokens[offset + 3:offset + 14]
        if any(not re.fullmatch(_NUM, token) for token in values):
            raise ValueError("SW数值参数格式无效")
        parameters = [_finite(token) for token in values]
        if parameters[0] <= 0 or parameters[1] <= 0 or parameters[2] <= 0:
            raise ValueError("首版SW协议要求epsilon、sigma和a为正")
        records.append((tuple(elements), parameters))
    keys = [elements for elements, _ in records]
    if len(set(keys)) != len(keys):
        raise ValueError("SW文件含重复元素三元组，参数选择不唯一")
    expected_element = expected_element or "Si"
    if (expected_element,) * 3 not in keys:
        raise ValueError(f"SW文件没有{expected_element} {expected_element} {expected_element}参数记录")
    return {"format": "sw", "units": "metal", "elements": sorted({e for triple in keys for e in triple}),
            "record_count": len(records), "validation_scope": "syntax_units_element_triples_and_basic_numeric_sanity_only",
            "engine_numerical_validation_required": True}


def inspect_model_asset(path: str | Path, kind: str, expected_element: str | None = None) -> dict:
    """Inspect a stored UPF or SW asset; reject clear incompatibilities.

    Model-weight formats have different validation and are deliberately outside
    this first CPU QE / Si-SW execution protocol.
    """
    if expected_element is not None and (expected_element not in atomic_numbers or expected_element == "X"):
        raise ValueError("待匹配的元素标签无效")
    text = _text(path)
    if kind == "pseudopotential":
        report = _upf(text, expected_element)
        from matwork.science.library import cutoff_metadata
        with Path(path).open('rb') as stream:
            report.update(cutoff_metadata(hashlib.file_digest(stream, 'sha256').hexdigest()))
        return report
    if kind == "potential":
        return _sw(text, expected_element)
    raise ValueError("此检查器仅支持QE UPF赝势与metal单位SW势")
