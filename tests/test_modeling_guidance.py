"""Interactive clarification must preserve chemistry and all understood intent."""
from collections import Counter

import pytest

from matwork.ai.modeling import propose_modeling
from matwork.ai.modeling_guidance import inspect_build_request
from matwork.science.structures import build_si_bulk


@pytest.mark.parametrize("vacuum", ["设置真空", "总真空间隙待确认", "真空待定"])
def test_interpreted_unspecified_vacuum_opens_explicit_parameter_card(vacuum):
    guidance = inspect_build_request("构建GaAs表面，3×3，" + vacuum)
    assert guidance is not None
    assert "vacuum_gap_angstrom" in guidance.missing_fields
    assert "vacuum_gap_angstrom" not in guidance.values
    assert guidance.repeat == (3, 3, 1)


@pytest.mark.parametrize("vacuum", ["不要设置真空", "真空无限大", "真空越厚越好", "真空大于20Å"])
def test_unresolved_vacuum_constraint_is_not_erased(vacuum):
    assert inspect_build_request("构建GaAs表面，3×3，" + vacuum) is None


@pytest.mark.parametrize("repeat", ["3*3", "3×3", "3x3", "3 x 3"])
def test_user_gaas_request_gets_local_missing_fields_and_builds_surface(repeat):
    original = f"构建GaAs表面，{repeat}"
    guidance = inspect_build_request(original)
    assert guidance is not None and guidance.original_question == original
    assert guidance.material == "GaAs" and guidance.crystal == "zincblende"
    assert guidance.is_surface and guidance.repeat == (3, 3, 1)
    assert guidance.values == {}
    assert guidance.missing_fields == ("a_angstrom", "miller", "layers", "vacuum_gap_angstrom")
    resolved = guidance.resolved_question({"a_angstrom": 5.65325, "miller": [0, 0, 1],
                                          "layers": 6, "vacuum_gap_angstrom": 20.0})
    proposal = propose_modeling(resolved)
    assert [operation.op for operation in proposal.plan.operations] == ["cleave", "supercell"]
    assert proposal.plan.recipe.a_angstrom == 5.65325
    result = proposal.build()
    assert len(result.sites) == 8 * 6 * 3 * 3
    assert Counter(site.symbol for site in result.sites) == {"Ga": 216, "As": 216}
    assert result.pbc == (True, True, False)
    extent = max(site.position[2] for site in result.sites) - min(site.position[2] for site in result.sites)
    assert result.cell[2][2] - extent == pytest.approx(20)
    assert result.metadata["optimized"] is False


def test_explicit_values_are_locked_and_only_missing_values_can_be_added():
    text = "搭建GaAs(110)表面结构，a=5.7Å，8个等价层，真空25Å，2*3"
    guidance = inspect_build_request(text)
    assert guidance.missing_fields == ()
    assert guidance.values == {"a_angstrom": 5.7, "miller": (1, 1, 0), "layers": 8, "vacuum_gap_angstrom": 25.0}
    resolved = guidance.resolved_question({})
    proposal = propose_modeling(resolved)
    assert proposal.plan.recipe.a_angstrom == 5.7
    assert proposal.plan.operations[0].miller == [1, 1, 0]
    assert proposal.plan.operations[0].layers == 8
    assert proposal.plan.operations[0].vacuum_gap_angstrom == 25
    assert proposal.plan.operations[1].repeat == [2, 3, 1]
    with pytest.raises(ValueError, match="不能覆盖"):
        guidance.resolved_question({"a_angstrom": 5.65325})
    with pytest.raises(ValueError, match="不是此请求"):
        guidance.resolved_question({"c_angstrom": 5.0})
    with pytest.raises(ValueError, match="不支持补齐"):
        guidance.resolved_question({"code": "anything"})


@pytest.mark.parametrize("suffix", [
    "，固定底部2层", "，删除第1个原子", "，沿a方向施加1%应变", "，选As终止",
    "，温度600K", "，Ga终止", "，在应变衬底上", "，真空一侧10Å", "，然后优化",
    "，再建立一个Si结构", "，晶格常数a=5.7Å", "，不要真空20Å", "，不要固定底部2层",
])
def test_complex_or_ambiguous_extra_intent_never_gets_canonicalized_away(suffix):
    assert inspect_build_request("搭建GaAs的表面结构，3*3" + suffix) is None


@pytest.mark.parametrize("question", [
    "构建GaAs(111)A表面，3*3", "构建GaAs表面，3*3，8层", "构建GaAs表面，a=5.7e0",
    "构建GaAs表面，a=5.7.3", "构建GaAs表面，3*3*1*2", "构建GaAs表面，(1000)",
    "构建GaN表面，u=0.375Å", "构建GaAs表面，晶格参数采用600K",
])
def test_unsupported_qualifiers_do_not_turn_into_missing_field_defaults(question):
    assert inspect_build_request(question) is None


@pytest.mark.parametrize("question", [
    "搭建GaAs表面，a=5.7Å，a=5.6Å", "搭建GaAs表面，a=5.7Å，晶格常数5.7Å",
    "搭建GaAs(001)(110)表面", "搭建GaAs表面，3*3，2*2*1",
    "搭建GaAs表面，真空20Å，真空25Å", "搭建GaAs表面，6个晶面层，8个晶面层",
    "搭建GaAs纤锌矿表面", "搭建GaN立方表面", "搭建GaAs表面，a=0.565325nm",
    "搭建GaAs表面，晶格常数单位nm", "搭建GaAs表面，u=0.375", "搭建GaAs(000)表面",
    "搭建GaAs表面，2×4重构", "搭建GaAs表面，氢钝化", "搭建GaAs表面，真空1Å",
    "搭建GaAs表面，0*3", "搭建GaAs表面，-3*3", "搭建GaAs(001)110表面", "搭建GaAs表面，原胞",
    "搭建GaAs体相，3*3", "搭建GaAs表面，不需要表面",
])
def test_conflicts_unsafe_units_and_unsupported_phases_stop_locally(question):
    with pytest.raises(ValueError):
        inspect_build_request(question)


def test_bulk_and_hexagonal_completion_preserve_explicit_values():
    guidance = inspect_build_request("搭建一个GaN的体相结构，a=3.19，2*2*1")
    assert guidance.missing_fields == ("c_angstrom", "u")
    proposal = propose_modeling(guidance.resolved_question({"c_angstrom": 5.19, "u": 0.377}))
    assert proposal.plan.recipe.repeat == [2, 2, 1]
    assert proposal.plan.recipe.a_angstrom == 3.19
    assert proposal.plan.recipe.c_angstrom == 5.19
    assert len(proposal.build().sites) == 16
    primitive = inspect_build_request("构建Ge原胞体相，a=5.66")
    assert len(propose_modeling(primitive.resolved_question({})).build().sites) == 2


def test_confirmation_cannot_omit_fields_use_non_numbers_or_mutate_original_values():
    guidance = inspect_build_request("构建GaAs(001)表面，a=5.7，3*3")
    with pytest.raises(ValueError, match="仍需补齐"):
        guidance.resolved_question({"layers": 6})
    with pytest.raises(ValueError):
        guidance.resolved_question({"layers": True, "vacuum_gap_angstrom": 20})
    with pytest.raises(ValueError):
        guidance.resolved_question({"layers": 6, "vacuum_gap_angstrom": float("nan")})
    guidance.values["a_angstrom"] = 6.0
    resolved = guidance.resolved_question({"layers": 6, "vacuum_gap_angstrom": 20})
    assert propose_modeling(resolved).plan.recipe.a_angstrom == 5.7


def test_current_edit_is_not_rewritten_as_a_new_build():
    assert inspect_build_request("当前结构，2*2*1超胞", current=build_si_bulk()) is None
    assert inspect_build_request("当前结构，2*2*1超胞") is None


def test_oversized_confirmation_stops_before_plan_generation():
    guidance = inspect_build_request("构建GaAs(001)表面，a=5.65325，40*40")
    with pytest.raises(ValueError, match="超过预览上限"):
        guidance.resolved_question({"layers": 6, "vacuum_gap_angstrom": 20})


def test_explicit_third_repeat_dimension_is_preserved_and_surface_execution_rejects_it():
    guidance = inspect_build_request("构建GaAs(001)表面，a=5.65325，3*3*2")
    assert guidance.repeat == (3, 3, 2)
    proposal = propose_modeling(guidance.resolved_question({"layers": 6, "vacuum_gap_angstrom": 20}))
    assert proposal.plan.operations[-1].repeat == [3, 3, 2]
    with pytest.raises(ValueError, match="表面扩胞只能"):
        proposal.build()


@pytest.mark.parametrize("repeat", ["3*3", "3×3", "3x3"])
def test_extended_offline_grammar_keeps_surface_repeat_and_natural_wording(repeat):
    proposal = propose_modeling(f"搭建一个GaAs(001)的表面结构，a=5.65325，6个晶面层，真空20Å，{repeat}")
    assert proposal.plan.operations[-1].repeat == [3, 3, 1]
    assert any("二维" in assumption for assumption in proposal.assumptions)
@pytest.mark.parametrize("question", [
    "构建GaAs表面，建立3×3超胞，并先预览结构。",
    "构建GaAs表面模型，构建3×3超胞，然后预览模型。",
    "构建GaAs表面，3×3超胞，仅预览。",
])
def test_reviewed_natural_wording_keeps_missing_parameter_guidance(question):
    result = inspect_build_request(question)
    assert result is not None and result.material == "GaAs" and result.repeat == (3, 3, 1)
    assert set(result.missing_fields) == {"a_angstrom", "miller", "layers", "vacuum_gap_angstrom"}


@pytest.mark.parametrize("suffix", ["不要预览", "预览能带", "预览后弛豫", "不要建立", "生成缺陷"])
def test_preview_filler_never_discards_an_unhandled_constraint(suffix):
    assert inspect_build_request("GaAs表面，3×3超胞，" + suffix) is None


@pytest.mark.parametrize("layers", ["6个等价晶面层", "6等价晶面层", "6个ASE等价晶面层",
                                    "等价晶面层数=6", "layers=6", "ase_layers=6"])
def test_equivalent_layer_aliases_survive_guidance_and_build(layers):
    question = "构建GaAs(001)表面，a=5.65325Å，" + layers + "，真空20Å，2×2超胞"
    guidance = inspect_build_request(question)
    assert guidance is not None and not guidance.missing_fields
    assert guidance.values["layers"] == 6
    proposal = propose_modeling(guidance.resolved_question({}))
    structure = proposal.build()
    assert proposal.plan.operations[0].layers == 6
    assert len(structure.sites) == 192 and structure.metadata["atomic_planes"] == 24


@pytest.mark.parametrize("layers", ["6个晶面层，8个等价晶面层", "layers=6，6个等价晶面层"])
def test_layer_aliases_do_not_hide_duplicate_original_fields(layers):
    with pytest.raises(ValueError, match="重复|冲突"):
        inspect_build_request("GaAs(001)表面，a=5.65325Å，真空20Å，" + layers)
