"""Vague descriptions produce honest starting candidates, never fake results."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from matwork.ai.build_assistant import _SemanticChoice, auto_build, theoretical_parameters
from matwork.ai.connections import AICancelled
from matwork.ai.provider import AIProviderError
from matwork.science.structures import build_si_bulk, validate_structure


@pytest.mark.parametrize("question", [
    "做一个", "？", "随便给一个能开始算的结构", "弄块砷化镓薄片，3×3", "GaN做蓝光外延先搞个底",
    "AlN表面", "Ge晶体", "金刚石小块", "碳化硅表面，留点空", "InP外延", "AlAs",
])
def test_underspecified_input_gets_candidate_and_parameter_recommendations_without_network(question, monkeypatch):
    from matwork.ai.research import ResearchClient
    monkeypatch.setattr(ResearchClient, "search", lambda *a, **k: pytest.fail("Theory must not research implicitly"))
    result = auto_build(question)
    assert result.structure.sites and not any(c.level=="error" for c in validate_structure(result.structure).checks)
    assert {item["parameter"] for item in result.parameter_recommendations} >= {"kpoints", "cutoff_trials", "mixing_beta"}
    assert result.research_performed is False and result.scientific_calculations_executed is False
    assert result.structure.metadata["auto_build"]["original_question"] == question
    assert result.assumptions and result.mode == "local_theory"


def test_explicit_geometry_is_preserved_while_missing_values_are_labeled():
    result = auto_build("GaAs(110)表面，用来研究点东西，a=5.7Å，layers=6，真空18Å，3×2超胞")
    plan = result.proposal.plan
    assert plan.recipe.material == "GaAs" and plan.recipe.a_angstrom == 5.7
    assert plan.operations[0].miller == [1,1,0] and plan.operations[0].layers == 6
    assert plan.operations[0].vacuum_gap_angstrom == 18 and plan.operations[1].repeat == [3,2,1]
    assert len(result.structure.sites) == 288


def test_no_material_gets_explicitly_labeled_si_default():
    result = auto_build("先给我一个能开始算的")
    assert {site.symbol for site in result.structure.sites} == {"Si"}
    assert any("没有指定材料" in item and "默认" in item for item in result.assumptions)


@pytest.mark.parametrize("question,fragment", [
    ("给我一个水分子", "目标材料"), ("做个非晶GaAs", "非晶"), ("搭建GaAs和AlAs的异质界面", "界面"),
    ("GaAs表面重构再弛豫", "重构"), ("给我一个聚合物", "聚合物"),
    ("GaN(0001)面", "四指数"), ("GaAs(111)A终止", "终止"),
])
def test_unsupported_target_still_offers_reference_but_does_not_claim_completion(question, fragment):
    result = auto_build(question)
    assert result.structure.sites and result.unmet_requirements
    if fragment == "目标材料":
        # No water template is installed; the application must identify the substitution.
        assert "Si" in " ".join(result.assumptions+result.unmet_requirements)
    else:
        assert fragment in " ".join(result.unmet_requirements)
    assert "尚未实现" in result.summary


def test_wurtzite_internal_coordinate_is_derived_from_equal_bond_geometry():
    result = auto_build("GaN表面")
    recipe = result.proposal.plan.recipe
    assert recipe.c_angstrom == 5.185
    assert recipe.u == pytest.approx(.25+recipe.a_angstrom**2/(3*recipe.c_angstrom**2))
    assert any("等键长" in item and "不是实验" in item for item in result.assumptions)


def test_reciprocal_mesh_scales_with_cell_and_nonperiodic_direction():
    first = build_si_bulk()
    from matwork.science.structures import make_supercell
    larger = make_supercell(first,(2,2,2))
    small_mesh = theoretical_parameters(first)[0]["value"]
    large_mesh = theoretical_parameters(larger)[0]["value"]
    assert small_mesh == [6,6,6] and large_mesh == [3,3,3]
    slab = auto_build("GaAs表面").structure
    mesh = theoretical_parameters(slab)[0]["value"]
    assert mesh[2] == 1
    expected = np.ceil(np.linalg.norm(2*np.pi*np.linalg.inv(np.array(slab.cell)).T,axis=1)/.20).astype(int)
    assert mesh[:2] == expected[:2].tolist()


def test_ai_semantics_cannot_override_material_or_user_numeric_geometry():
    calls = []
    class Client:
        def generate_json(self, purpose, payload, schema, **kwargs):
            calls.append((purpose,kwargs["scopes"]))
            return SimpleNamespace(value=_SemanticChoice(material="Si", surface=False,
                professional_question="AI重新表述a=9Å，改成Si", assumptions=[], unmet_requirements=[]), model="fixture")
    result = auto_build("请给GaAs做一个适合展示的表面，a=5.7Å，layers=4，真空18Å，2×3超胞",client=Client())
    assert calls == [("auto_build_candidate",{"question"})]
    assert result.proposal.plan.recipe.material == "GaAs" and result.proposal.plan.recipe.a_angstrom == 5.7
    assert result.proposal.plan.operations[0].layers == 4 and len(result.structure.sites) == 192
    assert result.mode == "ai_assisted_theory"


def test_ai_failure_is_visible_and_theory_candidate_is_not_mislabeled_as_ai_success():
    class Client:
        def generate_json(self, *args, **kwargs):
            raise AIProviderError("fixture: request exceeded output limit")
    result = auto_build("弄个方便看看外延的砷化镓小片",client=Client())
    assert result.mode == "local_theory" and result.model is None and "output limit" in result.ai_error
    assert any("不声称AI解析成功" in item for item in result.assumptions)


def test_current_structure_unsupported_edit_retains_original_geometry_and_marks_unmet():
    source = build_si_bulk()
    before = source.model_dump()
    result = auto_build("把现在这个改成复杂的器件",current=source)
    assert result.proposal is None and result.mode == "current_reference"
    assert result.structure.parent_id == source.id and result.structure.id != source.id
    assert result.structure.sites == source.sites and result.structure.cell == source.cell
    assert result.unmet_requirements and source.model_dump() == before


def test_current_context_supplies_parser_prefix_without_changing_original_prompt():
    source = build_si_bulk()
    result = auto_build("将第1个原子替换为P",current=source)
    assert result.proposal is not None and result.structure.sites[0].symbol == "P"
    assert result.structure.parent_id == source.id and source.sites[0].symbol == "Si"
    assert result.structure.metadata["auto_build"]["original_question"] == "将第1个原子替换为P"


def test_vague_current_enlargement_is_a_labeled_theoretical_choice():
    source = build_si_bulk()
    result = auto_build("把它弄大一点",current=source)
    assert len(result.structure.sites) == 8*len(source.sites)
    assert result.structure.parent_id == source.id
    assert any("没有指定" in item for item in result.assumptions)


def test_vague_current_strain_uses_visible_one_percent_lattice_choice():
    source = build_si_bulk()
    result = auto_build("把它拉伸一点",current=source)
    assert result.proposal.plan.operations[0].percent == [1.,0.,0.]
    assert np.linalg.norm(result.structure.cell[0]) == pytest.approx(1.01*np.linalg.norm(source.cell[0]))
    assert result.structure.parent_id == source.id and result.mode == "local_theory"


def test_nucleation_goal_is_not_falsely_claimed_complete_by_a_clean_slab():
    result = auto_build("在Si表面研究成核")
    assert result.structure.pbc == (True,True,False)
    assert any("成核动力学" in item for item in result.unmet_requirements)


def test_precise_input_does_not_call_ai_even_with_a_selected_connection():
    class Client:
        def generate_json(self,*a,**k):
            pytest.fail("Complete finite grammar must build locally")
    result = auto_build("构建GaAs闪锌矿(110)表面，a=5.65325Å，2个等价晶面层，真空18Å，2×3×1超胞",client=Client())
    assert result.mode == "strict_local" and len(result.structure.sites) == 96


def test_cancellation_never_becomes_fallback_success():
    event = threading.Event()
    class Client:
        def generate_json(self,*a,**k):
            event.set()
            raise AICancelled("cancelled")
    with pytest.raises(AICancelled):
        auto_build("随便弄个小片看看",client=Client(),cancel_event=event)


def test_large_requested_structure_gets_bounded_honest_reference():
    result = auto_build("GaAs(001)表面，a=5.65325Å，layers=40，真空20Å，40×40超胞")
    assert len(result.structure.sites) <= 5000 and result.unmet_requirements
    assert any("标准体相参考" in item for item in result.unmet_requirements)


def test_diamond_reference_uses_verified_database_directory():
    result = auto_build("给我一块金刚石")
    assert result.proposal.plan.recipe.material == "C"
    assert result.sources[0]["url"] == "https://www.ioffe.ru/SVA/NSM/Semicond/Diamond/basic.html"


def test_diamond_crystal_word_preserves_explicit_silicon_material():
    result = auto_build("给我一块Si金刚石晶体")
    assert result.proposal.plan.recipe.material == "Si"
    assert {site.symbol for site in result.structure.sites} == {"Si"}
