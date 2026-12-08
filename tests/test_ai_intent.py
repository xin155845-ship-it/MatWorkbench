"""Language interpretation preserves scientific constraints before user review."""
import json
import threading
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from matwork.ai.connections import AICancelled, _strict_provider_schema
from matwork.ai.intent import (
    ClarificationQuestion,
    IntentInterpretation,
    _check_equivalence,
    _IntentResponse,
    interpret_intent,
    resolve_intent,
)
from matwork.ai.provider import AIProviderError
from matwork.science.structures import build_si_bulk


class StubClient:
    def __init__(self, professional, *, result=None, event=None, error=None):
        self.output = {"professional_question": professional, "summary": "整理后的专业需求，待用户确认。", **(result or {})}
        self.calls = []
        self.event = event
        self.error = error

    def generate_json(self, task, payload, schema, **kwargs):
        self.calls.append((task, payload, schema, kwargs))
        if self.error:
            raise self.error
        if self.event:
            self.event.set()
        return SimpleNamespace(value=schema.model_validate(self.output), provider="fixture-provider", model="fixture-model")


def test_realistic_vague_request_has_professional_terms_without_invented_parameters():
    original = "  帮我做一块砷化镓薄片，横向纵向各三份，留两纳米真空  "
    normalized = interpret_intent(original)
    assert normalized.original_question == original
    assert normalized.professional_question == "构建GaAs表面，3×3超胞，真空20Å"
    assert normalized.mode == "deterministic_terminology" and normalized.model is None
    assert normalized.needs_confirmation and normalized.automatic_execution is False
    assert "未调用AI" in normalized.warnings[0]
    assert "晶格" not in normalized.professional_question and "001" not in normalized.professional_question
    assert not normalized.clarification_questions
    assert "周期性" in normalized.assumptions[0]
    assert all(mapping.original in original for mapping in normalized.term_mappings)


@pytest.mark.parametrize("source,fragment", [
    ("帮我做一块砷化镓表面，横向三乘三", "3×3"),
    ("当前结构，删除第一个原子", "第1个原子"),
    ("构建Si表面，八个晶面层", "8个晶面层"),
    ("GaAs表面，真空二点五纳米", "真空25Å"),
    ("GaAs表面，真空一百五十皮米", "真空1.5Å"),
    ("GaAs表面，横向三份，纵向两份", "3×2超胞"),
    ("Si体相，三乘二乘一超胞", "3×2×1超胞"),
    ("当前结构，沿x方向施加负二%应变", "-2%"),
])
def test_local_exact_chinese_counts_and_unit_conversion(source, fragment):
    assert fragment in interpret_intent(source).professional_question


@pytest.mark.parametrize("source", [
    "帮我做一块砷化镓表面，横向三乘三",
    "帮我做个砷化镓薄片，横向纵向各铺三份，先给我看看",
    "帮我弄个砷化镓薄片，横竖各三份",
])
def test_local_colloquial_surface_goes_directly_to_existing_parameter_guidance(source):
    from matwork.ai.modeling_guidance import inspect_build_request
    value = interpret_intent(source)
    guidance = inspect_build_request(value.professional_question)
    assert guidance is not None and guidance.material == "GaAs"
    assert guidance.repeat == (3, 3, 1)
    assert "a_angstrom" in guidance.missing_fields and "miller" in guidance.missing_fields


def test_research_speed_request_preserves_unchanged_cutoff_and_chosen_kpoints():
    source = "我想让硅的计算快一点，但别改截断能，帮我查查k点该怎么选"
    professional = "调研Si计算的加速设置，保持平面波截断能不变，研究k点采样的选择"
    value = interpret_intent(source, purpose="research", client=StubClient(professional,
        result={"research_terms": ["Si k point convergence cutoff unchanged"]}))
    assert value.professional_question == professional and value.needs_confirmation
    with pytest.raises(AIProviderError):
        interpret_intent(source, purpose="research", client=StubClient("调研Si计算的加速设置，调整平面波截断能，研究k点采样的选择"))


def test_repeat_without_direction_is_a_question_not_an_invented_supercell():
    value = interpret_intent("帮我弄个砷化镓薄片，铺三份")
    assert "3×3" not in value.professional_question
    assert value.clarification_questions[0].id == "repeat_direction"
    with pytest.raises(ValueError, match="请先确认"):
        resolve_intent(value)
    assert "仅沿x方向重复" in resolve_intent(value, answers={"repeat_direction": "仅沿x方向重复"})


def test_cloud_can_reorganize_colloquial_sentence_and_equivalent_units():
    source = "帮我做一块砷化镓薄片，横向纵向各三份，留两纳米真空"
    client = StubClient("构建GaAs表面，3×3超胞，真空20Å", result={
        "term_mappings": [{"original": "砷化镓", "professional": "GaAs", "explanation": "化学式"},
                          {"original": "薄片", "professional": "周期性表面模型", "explanation": "需要核对周期性边界"}],
        "assumptions": ["薄片暂理解为周期性表面；晶面、厚度和晶格常数待确认。"],
    })
    value = interpret_intent(source, client=client)
    assert value.professional_question == client.output["professional_question"]
    assert value.original_question == source and value.mode == "fixture-provider" and value.model == "fixture-model"
    task, payload, schema, kwargs = client.calls[0]
    assert task == "intent_normalization" and schema is _IntentResponse
    assert kwargs["scopes"] == {"question"} and "structure_summary" not in payload
    assert payload["question"] == source
    assert "不得默认补入" in payload["requirements"]


@pytest.mark.parametrize("source,professional", [
    ("GaAs表面", "GaN表面"),
    ("GaAs表面", "GaAs表面，a=5.65325Å"),
    ("GaAs表面，真空2nm", "GaAs表面，真空2Å"),
    ("GaAs表面，真空20Å", "GaAs表面，真空20nm"),
    ("GaAs表面，8个晶面层，真空20Å", "GaAs表面，20个晶面层，真空8Å"),
    ("GaN纤锌矿，a=3.2Å，c=5.2Å，u=0.375", "GaN纤锌矿，a=5.2Å，c=3.2Å，u=0.375"),
    ("Si体相，2×3×1超胞", "Si体相，3×2×1超胞"),
    ("Si(0,1,1)表面", "Si(1,1,0)表面"),
    ("当前结构，将第1个原子替换为P", "当前结构，将第1个原子替换为B"),
    ("当前结构，沿a轴施加2%应变", "当前结构，沿c轴施加2%应变"),
    ("当前结构，固定底部2层", "当前结构，固定顶部2层"),
    ("Si表面，8个原子层", "Si表面，8个晶面层"),
    ("GaN纤锌矿体相", "GaN闪锌矿体相"),
    ("Si体相，温度300K", "Si体相，温度400K"),
])
def test_cloud_cannot_change_material_numbers_units_or_geometrical_roles(source, professional):
    with pytest.raises(AIProviderError):
        interpret_intent(source, client=StubClient(professional))


@pytest.mark.parametrize("source,professional", [
    ("当前结构，不要删除原子", "当前结构，删除原子"),
    ("当前结构，不要固定底部2层", "当前结构，固定底部2层"),
    ("Si表面，不做重构", "Si表面，做重构"),
    ("GaAs表面，不要太厚", "GaAs表面，较薄"),
    ("GaAs表面，吸附H", "GaAs表面，H"),
    ("Si表面，氢钝化", "Si表面，氢"),
    ("当前结构，扩成2×2×1超胞", "当前结构，扩成2×2×1超胞，删除选中的原子"),
    ("当前结构，删除选中的原子", "当前结构，删除选中的原子，再删除顶部原子"),
    ("当前结构，先扩成2×2×1超胞，再删除第1个原子", "当前结构，先删除第1个原子，再扩成2×2×1超胞"),
    ("当前结构，扩成2×2×1超胞", "当前结构，扩成2×2×1超胞，解除固定"),
])
def test_cloud_never_drops_changes_adds_or_reorders_operations(source, professional):
    with pytest.raises(AIProviderError):
        interpret_intent(source, client=StubClient(professional))


@pytest.mark.parametrize("source,professional", [
    ("当前结构，别删除原子", "当前结构，保留所有原子"),
    ("Si表面，不做重构", "Si未重构表面"),
    ("Si(001)表面", "Si(0,0,1)表面"),
    ("GaAs表面，真空二十埃", "GaAs表面，真空2nm"),
    ("当前结构，固定底下2层", "当前结构，固定底部2层"),
    ("当前结构，删除第一个原子", "当前结构，删除第1个原子"),
    ("帮我做一块砷化镓表面，横向三乘三", "构建GaAs表面，3×3超胞"),
])
def test_cloud_retains_safe_equivalent_expression(source, professional):
    assert interpret_intent(source, client=StubClient(professional)).professional_question == professional


def test_unsupported_and_contradictory_requests_remain_reviewable():
    value = interpret_intent("GaAs表面，吸附H，不要删除原子，但是删除第1个原子")
    assert "吸附H" in value.professional_question and "不要删除" in value.professional_question
    assert any("adsorb" in item for item in value.unresolved)
    assert any(q.id == "conflicting_operations" and q.required for q in value.clarification_questions)
    source = "GaAs表面，吸附H"
    result = interpret_intent(source, client=StubClient(source, result={"unresolved": ["吸附操作由计划阶段核对支持范围。"]}))
    assert result.unresolved and result.automatic_execution is False


def test_authorized_structure_summary_is_minimal_and_traceable():
    structure = build_si_bulk()
    structure.name = "private-unpublished-name"
    structure.metadata["secret"] = "D:/private/path"
    original = "帮我查一下这块材料怎么选截断能和k点"
    client = StubClient("研究当前Si材料的平面波截断能与k点采样设置", result={"research_terms": ["Si plane wave cutoff k point convergence"]})
    result = interpret_intent(original, purpose="research", current=structure, client=client)
    _, payload, _, kwargs = client.calls[0]
    assert kwargs["scopes"] == {"question", "structure_summary"}
    assert set(payload["structure_summary"]) == {"formula", "atom_count", "element_counts", "pbc"}
    assert payload["structure_summary"]["element_counts"] == {"Si": 8}
    text = json.dumps(payload)
    for private in (structure.id, structure.name, "metadata", "position", "cell_angstrom", "D:/private", structure.sites[0].atom_id):
        assert private not in text
    assert result.original_question == original


def test_unneeded_selected_structure_is_not_sent_for_an_explicit_new_material():
    client = StubClient("研究GaAs表面参数", result={"research_terms": ["GaAs surface parameters"]})
    interpret_intent("研究GaAs表面参数", purpose="research", current=build_si_bulk(), client=client)
    assert client.calls[0][3]["scopes"] == {"question"}
    assert "structure_summary" not in client.calls[0][1]


@pytest.mark.parametrize("terms", [["GaN surface parameters"], ["GaAs surface vacuum 20Å"]])
def test_research_terms_cannot_silently_add_material_or_numeric_constraints(terms):
    with pytest.raises(AIProviderError, match="检索词"):
        interpret_intent("研究GaAs表面参数", purpose="research", client=StubClient("研究GaAs表面参数", result={"research_terms": terms}))


def test_cloud_error_does_not_silently_claim_offline_success():
    client = StubClient("GaAs表面", error=AIProviderError("连接超时"))
    with pytest.raises(AIProviderError, match="连接超时"):
        interpret_intent("GaAs表面", client=client)
    assert len(client.calls) == 1


def test_cancellation_before_and_after_response_discards_result():
    event = threading.Event()
    event.set()
    client = StubClient("GaAs表面")
    with pytest.raises(AICancelled):
        interpret_intent("GaAs表面", client=client, cancel_event=event)
    assert not client.calls
    event.clear()
    client = StubClient("GaAs表面", event=event)
    with pytest.raises(AICancelled):
        interpret_intent("GaAs表面", client=client, cancel_event=event)


@pytest.mark.parametrize("source", ["", "   ", "x" * 2001, "GaAs\0表面", 123])
def test_invalid_input_is_rejected_before_network(source):
    client = StubClient("GaAs表面")
    with pytest.raises(ValueError):
        interpret_intent(source, client=client)
    assert not client.calls


@pytest.mark.parametrize("source", ["真空1e999999999nm", "真空1e-999999999nm"])
def test_extreme_exponents_are_bounded_before_unit_formatting(source):
    client = StubClient(source)
    with pytest.raises(ValueError, match="数量级"):
        interpret_intent(source, client=client)
    assert not client.calls


@pytest.mark.parametrize("output", [
    {"professional_question": " "},
    {"summary": ""},
    {"unexpected": "value"},
    {"clarification_questions": [{"id": "one", "question": "方向"}, {"id": "one", "question": "尺寸"}]},
    {"assumptions": ["x" * 601]},
    {"research_terms": ["x"] * 13},
])
def test_cloud_schema_is_bounded_strict_and_nonempty(output):
    with pytest.raises(ValidationError):
        _IntentResponse.model_validate({"professional_question": "GaAs表面", "summary": "解释", **output})


def test_untrusted_mapping_cannot_claim_nonexistent_source_words():
    client = StubClient("GaAs表面", result={"term_mappings": [{"original": "用户明确给出的20Å", "professional": "20Å"}]})
    with pytest.raises(AIProviderError, match="术语对照"):
        interpret_intent("GaAs表面", client=client)


def test_explicit_review_allows_user_edit_and_collects_only_current_answers():
    value = interpret_intent("GaAs表面，真空20Å")
    assert resolve_intent(value, professional_question="GaAs表面，真空25Å") == "GaAs表面，真空25Å"
    with pytest.raises(ValueError, match="不属于"):
        resolve_intent(value, answers={"foreign": "3×3超胞"})
    with pytest.raises(ValueError):
        resolve_intent(value, professional_question="")
    assert value.original_question == "GaAs表面，真空20Å"


def test_manual_clarification_options_are_not_treated_as_model_parameters():
    value = IntentInterpretation(original_question="铺开", professional_question="重复结构", summary="方向待确认", mode="fixture",
        clarification_questions=[ClarificationQuestion(id="direction", question="在哪个方向重复？", options=["沿x方向重复"])] )
    assert resolve_intent(value, answers={"direction": "沿y方向重复"}) == "重复结构，沿y方向重复"
    with pytest.raises(ValueError):
        resolve_intent(value, answers={"direction": "x" * 601})


def test_provider_schema_supports_all_supported_strict_json_protocols():
    schema = _strict_provider_schema(_IntentResponse.model_json_schema())
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == set(schema["required"])


def test_technical_acronyms_are_not_false_chemical_formulas():
    _check_equivalence("研究Si的SCF收敛", "研究Si电子自洽迭代收敛", purpose="research")


@pytest.mark.parametrize("before,after", [("6个等价晶面层", "6个原子平面"),
                                         ("6个原子平面", "6个等价晶面层"),
                                         ("layers=6", "6层")])
def test_layer_alias_normalization_does_not_exchange_geometric_meanings(before, after):
    with pytest.raises(AIProviderError, match="定义"):
        _check_equivalence("GaAs表面，" + before, "GaAs表面，" + after, purpose="modeling")


def test_layer_alias_normalization_keeps_equal_equivalent_counts():
    _check_equivalence("GaAs表面，layers=6", "GaAs表面，6个等价晶面层", purpose="modeling")

