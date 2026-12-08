"""Inspectable rule suggestions; no LLM or trained predictor is connected."""
from __future__ import annotations

import re


def plan(question: str, structure=None) -> dict:
    if not question.strip():
        raise ValueError("请描述研究目标")
    md = any(word in question.lower() for word in ("md", "分子动力学", "退火", "温度", "lammps"))
    steps = (["检查Si结构、周期边界和SW势来源", "生成最小化及NVT/NVE阶段的输入预览", "选择固定随机种子并检查时间步", "由AiiDA提交并保留真实输出", "检查能量漂移、阶段边界与统计采样"] if md else ["核对结构、周期性、泛函、赝势、自旋与参考态", "生成截断能与k点收敛候选计划", "预览SCF/结构优化输入和计算预算", "由AiiDA执行并检查电子与离子收敛", "保存原始输出及最终精度检查证据"])
    cautions = ["当前为可审阅规则计划，尚未连接大语言模型或训练型参数预测器。", "建议不自动修改泛函、赝势、电荷、自旋、占据或最终精度。", "计算结果与加速收益必须由实际运行及同精度对照确定。"]
    if any(word in question.lower() for word in ("表面", "吸附", "slab")):
        cautions.append("表面任务须另核对终止面、真空、固定层、覆盖度与参考态；当前计划不证明协议已经验收。")
    if any(word in question.lower() for word in ("mc", "蒙特卡洛", "能带", "dos")):
        cautions.append("所要求的高级流程可能尚未启用，应以引擎能力检查为准。")
    return {"mode": "rules", "question": question.strip(), "structure_id": getattr(structure, "id", None), "steps": steps, "cautions": cautions, "automatic_execution": False}


def diagnose(engine: str, text: str) -> dict:
    if engine not in {"qe", "lammps"}:
        raise ValueError("仅支持qe或lammps日志")
    if not text.strip():
        raise ValueError("日志内容不能为空")
    lower = text.lower()
    suggestions = []
    if "convergence not achieved" in lower or "not converged" in lower:
        suggestions.append({"code": "SCF_NOT_CONVERGED", "message": "检查SCF残差趋势；在原精度与总预算不变的前提下审阅mixing_beta或迭代上限。", "requires_review": True})
    if any(word in lower for word in ("out of memory", "cannot allocate", "oom")):
        suggestions.append({"code": "MEMORY", "message": "停止新增重任务，核对内存峰值和实际并行配置；缩小研究模型应建立新科学方案。", "requires_review": True})
    if "lost atoms" in lower or re.search(r"(?i)(?<![a-z])nan(?![a-z])", text) or "atoms too close" in lower:
        suggestions.append({"code": "UNSTABLE_STRUCTURE", "message": "检查原子间距、单位、势映射、时间步和积分阶段，不建议自动忽略丢失原子或NaN。", "requires_review": True})
    if "no such file" in lower or "cannot open" in lower or "not found" in lower:
        suggestions.append({"code": "MISSING_ASSET", "message": "核对已登记资产、相对路径与文件哈希；不得用未知势或赝势自动替换。", "requires_review": True})
    if not suggestions:
        suggestions.append({"code": "REVIEW_LOG", "message": "规则未定位明确原因；查看完整输入、输出和执行状态，不据此宣布计算成功。", "requires_review": True})
    evidence_patterns = {
        "SCF_NOT_CONVERGED": r"convergence not achieved|not converged",
        "MEMORY": r"out of memory|cannot allocate|\boom\b",
        "UNSTABLE_STRUCTURE": r"lost atoms|(?<![a-z])nan(?![a-z])|atoms too close",
        "MISSING_ASSET": r"no such file|cannot open|not found",
    }
    for suggestion in suggestions:
        pattern = evidence_patterns.get(suggestion["code"])
        suggestion["evidence"] = [line[:500] for line in text.splitlines() if pattern and re.search(pattern, line, re.I)][:20]
    return {"mode": "rules", "engine": engine, "suggestions": suggestions, "patch": {}, "protected_fields": ["functional", "pseudopotentials", "total_charge", "spin_polarized", "occupations", "conv_thr_ry", "force_threshold_ev_a"], "cautions": ["这是规则诊断，未调用LLM，未预测加速效果；不会自动执行建议。"]}
