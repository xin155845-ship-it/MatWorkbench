"""Real geometry and adversarial boundaries for the executable modeling plans."""
import json
import threading
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from matwork.ai.connections import AICancelled, _strict_provider_schema
from matwork.ai.modeling import ModelingProposal, _PlanResponse, propose_modeling
from matwork.ai.provider import AIProviderError
from matwork.science.structures import build_si_bulk, build_si_slab


class StubClient:
    def __init__(self, output=None, *, cancel_event=None):
        self.output = output
        self.calls = []
        self.cancel_event = cancel_event

    def generate_json(self, task, payload, schema, **kwargs):
        self.calls.append((task, payload, kwargs))
        output = self.output or {"plan": payload["recognized_plan"], "assumptions": ["fixture model"], "refusal": None}
        if self.cancel_event is not None:
            self.cancel_event.set()
        return SimpleNamespace(value=schema.model_validate(output), provider="fixture-provider", model="fixture-model")


def output(plan):
    return {"plan": plan, "assumptions": [], "refusal": None}


def test_ai_can_call_shared_rotation_and_custom_crystal_contract():
    current = build_si_bulk()
    client = StubClient(output({'source': 'current', 'operations': [
        {'op': 'rotate', 'selection': {'mode': 'all'}, 'axis': [0., 0., 1.],
         'angle_degrees': 90., 'center_angstrom': [0., 0., 0.]}]}))
    proposal = propose_modeling('把当前全部原子绕z轴旋转90度', current=current, client=client)
    assert proposal.build(current).parent_id == current.id
    client.output = output({'source': 'definition', 'definition': {
        'name': 'GaAs', 'spacegroup': 216, 'cell_parameters': [5.65, 5.65, 5.65, 90., 90., 90.],
        'basis': [{'element': 'Ga', 'fractional': [0., 0., 0.]},
                  {'element': 'As', 'fractional': [.25, .25, .25]}]}})
    proposal = propose_modeling('自定义晶体，GaAs空间群216，a=5.65Å，基元Ga(0,0,0)、As(0.25,0.25,0.25)', client=client)
    assert len(proposal.build().sites) == 8


def test_legacy_bulk_and_atom_plane_recipe_remain_compatible():
    bulk = propose_modeling("构建Si金刚石体相，晶格常数5.43Å，2×2×2超胞")
    assert bulk.mode == "deterministic_rule" and bulk.automatic_execution is False
    assert bulk.plan.recipe.repeat == [2, 2, 2] and not bulk.plan.operations
    assert len(bulk.build().sites) == 64
    assert bulk.build().metadata["recipe_provenance"]["mode"] == "deterministic_rule"
    slab = propose_modeling("Si(001) slab layers=8 vacuum=15 2x2x1")
    assert slab.plan.recipe.kind == "si001_slab" and slab.plan.recipe.atomic_planes == 8
    assert len(slab.build().sites) == 32


def test_new_111_surface_and_bottom_fix_is_one_executable_plan():
    proposal = propose_modeling("构建Si(111)表面，晶格常数5.43Å，6个晶面层，真空20Å，固定底部2层")
    assert [op.op for op in proposal.plan.operations] == ["cleave", "fix"]
    assert proposal.plan.operations[0].miller == [1, 1, 1]
    assert proposal.plan.operations[0].layers == 6
    result = proposal.build()
    assert result.pbc == (True, True, False)
    gap = result.cell[2][2] - (max(s.position[2] for s in result.sites) - min(s.position[2] for s in result.sites))
    assert gap == pytest.approx(20.0)
    assert 0 < sum(all(s.fixed) for s in result.sites) < len(result.sites)
    assert result.metadata["modeling_provenance"]["plan"]["operations"][1]["op"] == "fix"
    assert any("等价晶面层" in a for a in proposal.assumptions)
    assert any("极性" in warning for warning in proposal.warnings)


@pytest.mark.parametrize("question,formula,count", [
    ("构建Ge金刚石体相，a=5.66，2×1×1超胞", {"Ge"}, 16),
    ("构建C金刚石体相，a=3.57", {"C"}, 8),
    ("构建SiC闪锌矿体相，a=4.36", {"Si", "C"}, 8),
    ("构建AlAs闪锌矿体相，a=5.66", {"Al", "As"}, 8),
    ("构建InP闪锌矿体相，a=5.87", {"In", "P"}, 8),
    ("构建AlN纤锌矿体相，a=3.11，c=4.98，u=0.382", {"Al", "N"}, 4),
])
def test_explicit_material_recipes_build_real_geometry(question, formula, count):
    result = propose_modeling(question).build()
    assert {site.symbol for site in result.sites} == formula
    assert len(result.sites) == count


def test_current_supercell_substitution_and_vacancy_preserve_source():
    current = build_si_bulk()
    initial = current.model_dump()
    expanded = propose_modeling("当前结构扩成2×2×1超胞", current=current).build(current)
    assert len(expanded.sites) == 32
    substituted = propose_modeling("当前结构，将第1个原子替换为P", current=current).build(current)
    assert substituted.sites[0].symbol == "P"
    assert substituted.sites[0].atom_id == current.sites[0].atom_id
    deleted = propose_modeling("当前结构，删除第1个原子", current=current).build(current)
    assert len(deleted.sites) == 7 and current.sites[0].atom_id not in {s.atom_id for s in deleted.sites}
    assert current.model_dump() == initial


def test_current_strain_has_exact_vector_scaling_and_selected_sites_are_explicit():
    current = build_si_bulk()
    proposal = propose_modeling("当前结构，沿x方向施加2%应变", current=current)
    strained = proposal.build(current)
    assert strained.cell[0][0] == pytest.approx(current.cell[0][0] * 1.02)
    assert strained.cell[1] == current.cell[1]
    selected = propose_modeling("当前结构，固定所选原子", current=current, selected_indices=[1, 3]).build(current)
    assert [i + 1 for i, site in enumerate(selected.sites) if all(site.fixed)] == [1, 3]
    with pytest.raises(ValueError, match="没有选中"):
        propose_modeling("当前结构，固定所选原子", current=current)
    with pytest.raises(ValueError, match="非正交"):
        propose_modeling("当前结构，沿x方向施加2%应变", current=build_si_bulk(cubic=False))


def test_operation_order_and_repeated_selection_operations_are_preserved():
    current = build_si_bulk()
    proposal = propose_modeling("当前结构，2×2×1超胞，然后删除第1个原子，再固定第2个原子", current=current)
    assert [op.op for op in proposal.plan.operations] == ["supercell", "delete", "fix"]
    result = proposal.build(current)
    assert len(result.sites) == 31 and result.sites[1].fixed == (True, True, True)


def test_slab_vacuum_and_cartesian_translation_are_executable():
    current = build_si_slab()
    result = propose_modeling("当前结构，真空设为20Å，解除固定所有原子", current=current).build(current)
    extent = max(s.position[2] for s in result.sites) - min(s.position[2] for s in result.sites)
    assert result.cell[2][2] - extent == pytest.approx(20)
    assert not any(any(site.fixed) for site in result.sites)
    moved = propose_modeling("当前结构，将所有原子沿x方向平移1Å", current=current).build(current)
    assert moved.sites[0].position[0] == pytest.approx(current.sites[0].position[0] + 1)


@pytest.mark.parametrize("question", [
    "构建Si(111)表面，6层，真空20Å", "构建GaN纤锌矿，a=3.2", "构建Ge体相",
    "构建Si体相，a=5.4，a=5.5", "构建Si体相，随便加一层铜", "构建Si体相，转成二维器件",
    "构建Si体相，运行 `import os`", "构建Si(111)重构表面，6个晶面层", "构建Si体相，吸附H",
])
def test_offline_never_ignores_unconsumed_or_unsupported_intent(question):
    with pytest.raises(ValueError):
        propose_modeling(question)


def test_current_source_and_same_id_mutation_are_detected_at_build():
    current = build_si_bulk()
    proposal = propose_modeling("当前结构，删除第1个原子", current=current)
    with pytest.raises(ValueError, match="当前结构已改变"):
        proposal.build()
    changed = current.model_copy(deep=True)
    changed.sites[1].position = (1.0, 2.0, 3.0)
    with pytest.raises(ValueError, match="当前结构已改变"):
        proposal.build(changed)
    with pytest.raises(ValueError):
        propose_modeling("当前结构", current=current)
    with pytest.raises(ValueError):
        propose_modeling("当前结构，删除第1个原子")
    with pytest.raises(ValueError):
        propose_modeling("Si bulk").build(current)


@pytest.mark.parametrize("indices", [[True], [0], [1, 1], [9], [1.0]])
def test_selection_indices_are_strict_and_bounded(indices):
    with pytest.raises(ValueError):
        propose_modeling("当前结构，固定所选原子", current=build_si_bulk(), selected_indices=indices)


def test_cloud_receives_only_allowlisted_summary_and_uses_real_provenance():
    current = build_si_bulk()
    current.name = "private-name-not-for-service"
    current.metadata["private_notes"] = "D:/private/secret-research"
    client = StubClient()
    proposal = propose_modeling("当前结构，将所选原子替换为P", current=current, selected_indices=[1], client=client)
    task, payload, args = client.calls[0]
    assert task == "structure_plan" and args["scopes"] == {"question", "structure_summary"}
    assert set(payload["structure_summary"]) == {"structure_id", "formula", "atom_count", "element_counts", "cell_angstrom", "pbc", "selected_indices"}
    serialized = json.dumps(payload)
    for value in (current.name, "private_notes", "D:/private", "position", current.sites[0].atom_id):
        assert value not in serialized
    assert proposal.mode == "fixture-provider" and proposal.model == "fixture-model"
    assert proposal.build(current).sites[0].symbol == "P"


def test_cloud_new_recipe_does_not_request_structure_scope_or_metadata():
    client = StubClient()
    proposal = propose_modeling("构建Si体相", client=client)
    assert client.calls[0][2]["scopes"] == {"question"}
    assert "structure_summary" not in client.calls[0][1]
    assert any("5.43" in text for text in proposal.assumptions)


def test_cloud_cannot_change_source_or_parsed_parameter_or_drop_operation():
    current = build_si_bulk()
    recipe = {"kind": "bulk", "material": "Si", "crystal": "diamond", "a_angstrom": 5.43}
    client = StubClient(output({"source": "recipe", "recipe": recipe, "operations": []}))
    with pytest.raises(AIProviderError, match="模式"):
        propose_modeling("当前结构，删除第1个原子", current=current, client=client)
    client.output = output({"source": "current", "recipe": None, "operations": []})
    with pytest.raises((AIProviderError, ValidationError)):
        propose_modeling("当前结构，删除第1个原子", current=current, client=client)
    recipe["a_angstrom"] = 5.5
    client.output = output({"source": "recipe", "recipe": recipe, "operations": []})
    with pytest.raises(AIProviderError, match="改变|遗漏"):
        propose_modeling("构建Si体相，晶格常数5.43Å", client=client)


def test_cloud_may_not_invent_non_si_lattice_or_defect_site():
    client = StubClient(output({"source": "recipe", "recipe": {
        "kind": "bulk", "material": "Ge", "crystal": "diamond", "a_angstrom": 5.66}, "operations": []}))
    with pytest.raises(AIProviderError, match="显式"):
        propose_modeling("帮我做一个Ge模型", client=client)
    client.output = output({"source": "current", "recipe": None, "operations": [
        {"op": "delete", "selection": {"mode": "indices", "indices": [1]}}]})
    client.calls.clear()
    with pytest.raises(ValueError, match="编号"):
        propose_modeling("当前结构，制造一个空位", current=build_si_bulk(), client=client)
    assert not client.calls


def test_unsupported_operation_is_rejected_before_any_cloud_request():
    client = StubClient()
    with pytest.raises(ValueError, match="不支持"):
        propose_modeling("构建Si表面并吸附氢", client=client)
    assert client.calls == []


@pytest.mark.parametrize("question", ["构建4H-SiC，a=3.1", "构建6H-SiC，a=3.1", "构建石墨烯，a=2.46"])
def test_unsupported_polymorph_is_rejected_before_cloud(question):
    client = StubClient()
    with pytest.raises(ValueError):
        propose_modeling(question, client=client)
    assert client.calls == []


def test_cloud_may_not_change_requested_phase_or_silently_omit_requested_action():
    client = StubClient(output({"source": "recipe", "recipe": {
        "kind": "bulk", "material": "GaN", "crystal": "wurtzite", "cubic": False,
        "a_angstrom": 3.2, "c_angstrom": 5.2, "u": .375}, "operations": []}))
    with pytest.raises(AIProviderError, match="晶型"):
        propose_modeling("帮我做GaN闪锌矿模型，a=3.2 c=5.2 u=0.375", client=client)
    current = build_si_bulk()
    client.output = output({"source": "current", "recipe": None, "operations": [
        {"op": "supercell", "repeat": [2, 2, 1]}]})
    with pytest.raises(AIProviderError, match="遗漏"):
        propose_modeling("请处理当前的模型做2x2x1超胞，然后把第1个原子替换成P", current=current, client=client)


def test_snapshot_selection_cannot_shift_after_a_delete():
    current = build_si_bulk()
    with pytest.raises(ValueError, match="编号"):
        propose_modeling("当前结构，删除第1个原子，再固定所选原子", current=current, selected_indices=[2])
    result = propose_modeling("当前结构，固定所选原子，再删除第1个原子", current=current,
        selected_indices=[2]).build(current)
    assert result.sites[0].atom_id == current.sites[1].atom_id and all(result.sites[0].fixed)


def test_cloud_cannot_treat_cartesian_strain_as_lattice_strain_in_nonorthogonal_cell():
    current = build_si_bulk(cubic=False)
    client = StubClient(output({"source": "current", "recipe": None,
        "operations": [{"op": "strain", "percent": [2.0, 0.0, 0.0]}]}))
    with pytest.raises(ValueError, match="a/b/c"):
        propose_modeling("当前结构，请对它沿x方向施加2%应变", current=current, client=client)
    proposal = propose_modeling("当前结构，沿a方向施加2%应变", current=current)
    result = proposal.build(current)
    assert result.cell[0] == pytest.approx(tuple(1.02 * v for v in current.cell[0]))


def test_cloud_cartesian_strain_after_cut_is_rejected():
    client = StubClient(output({"source": "recipe", "recipe": {
        "kind": "bulk", "material": "Si", "crystal": "diamond", "a_angstrom": 5.43},
        "operations": [{"op": "cleave", "miller": [1, 1, 1], "layers": 6, "vacuum_gap_angstrom": 20.0},
                       {"op": "strain", "percent": [2.0, 0.0, 0.0]}]}))
    with pytest.raises(ValueError, match="a/b/c"):
        propose_modeling("先帮我做Si(111)表面，6个晶面层，真空20Å，再沿x方向加2%应变", client=client)


@pytest.mark.parametrize("question", ["请帮我做一个碳化硅模型，a=4.36", "请帮我做二氧化硅模型，a=5.43"])
def test_cloud_cannot_turn_a_compound_name_into_a_constituent_element(question):
    client = StubClient(output({"source": "recipe", "recipe": {
        "kind": "bulk", "material": "Si", "crystal": "diamond", "a_angstrom": float(question.split("a=")[1])},
        "operations": []}))
    with pytest.raises(AIProviderError, match="材料"):
        propose_modeling(question, client=client)


@pytest.mark.parametrize("unit", ["nm", "bohr", "pm", "a.u.", "a₀", "纳米", "picometers", "μm", "[nm]"])
def test_cloud_cannot_drop_explicit_non_angstrom_lattice_unit(unit):
    # This response was previously accepted with the same numeric value despite
    # the different physical length in the instruction.
    client = StubClient(output({"source": "recipe", "recipe": {
        "kind": "bulk", "material": "Si", "crystal": "diamond", "a_angstrom": 5.43}, "operations": []}))
    with pytest.raises(ValueError, match="长度仅支持"):
        propose_modeling(f"请建立Si体相，a=5.43{unit}", client=client)
    assert client.calls == [], "reject incompatible units before spending a model request"


@pytest.mark.parametrize("question,operation", [
    ("当前结构，请把总真空设为20nm", {"op": "vacuum", "gap_angstrom": 20.0}),
    ("当前结构，请将所有原子沿x方向平移1bohr", {"op": "translate", "selection": {"mode": "all"}, "delta_angstrom": [1.0, 0.0, 0.0]}),
    ("当前结构，真空设为20，长度单位是nm", {"op": "vacuum", "gap_angstrom": 20.0}),
    ("当前结构，真空设为20，单位为原子单位", {"op": "vacuum", "gap_angstrom": 20.0}),
])
def test_cloud_cannot_discard_vacuum_or_translation_units(question, operation):
    client = StubClient(output({"source": "current", "recipe": None, "operations": [operation]}))
    with pytest.raises(ValueError, match="长度仅支持"):
        propose_modeling(question, current=build_si_slab(), client=client)
    assert client.calls == []


def test_cartesian_translation_does_not_change_lattice_strain_direction():
    current = build_si_bulk(cubic=False)
    question = "当前结构，将所有原子沿x方向平移1Å，然后沿a方向施加2%应变"
    proposal = propose_modeling(question, current=current)
    assert [op.op for op in proposal.plan.operations] == ["translate", "strain"]
    assert proposal.build(current).cell[0] == pytest.approx(tuple(1.02 * v for v in current.cell[0]))
    assert propose_modeling(question, current=current, client=StubClient()).build(current).cell[0] == pytest.approx(
        tuple(1.02 * v for v in current.cell[0]))


@pytest.mark.parametrize("unit", ["Å", "angstrom", "埃"])
def test_supported_angstrom_units_still_build_with_cloud_plan(unit):
    proposal = propose_modeling(f"构建Si体相，a=5.43{unit}", client=StubClient())
    assert proposal.build().cell[0][0] == pytest.approx(5.43)


def test_cancelled_before_or_after_cloud_and_before_build_never_returns_geometry():
    event = threading.Event()
    event.set()
    with pytest.raises(AICancelled):
        propose_modeling("Si bulk", cancel_event=event)
    event.clear()
    client = StubClient(cancel_event=event)
    with pytest.raises(AICancelled):
        propose_modeling("Si bulk", client=client, cancel_event=event)
    proposal = propose_modeling("Si bulk")
    with pytest.raises(AICancelled):
        proposal.build(cancel_event=event)


def test_unsafe_model_copy_cannot_bypass_binding_or_operation_schema():
    proposal = propose_modeling("Si bulk")
    forged = proposal.model_copy(update={"automatic_execution": True})
    with pytest.raises(ValidationError):
        forged.build()
    with pytest.raises(ValidationError):
        ModelingProposal.model_validate({**proposal.model_dump(), "run_code": "malicious"})


def test_openai_strict_schema_uses_disjoint_anyof_but_local_tags_stay_strict():
    schema = _PlanResponse.model_json_schema()
    assert "discriminator" in json.dumps(schema)
    converted = _strict_provider_schema(schema)
    assert "discriminator" not in json.dumps(converted) and "oneOf" not in json.dumps(converted)
    assert "anyOf" in json.dumps(converted)
    assert "discriminator" in json.dumps(schema), "conversion must not mutate the local validator schema"
    with pytest.raises(ValidationError):
        _PlanResponse.model_validate(output({"source": "current", "recipe": None,
            "operations": [{"op": "run_shell", "command": "anything"}]}))


def _gaas_cloud_fixture_plan():
    return {"source": "recipe", "recipe": {"kind": "bulk", "material": "GaAs",
            "crystal": "zincblende", "a_angstrom": 5.65325},
            "operations": [{"op": "cleave", "miller": [0, 0, 1], "layers": 6,
                            "vacuum_gap_angstrom": 20.0},
                           {"op": "supercell", "repeat": [3, 3, 1]}]}


def test_reported_complex_vacancy_request_stops_locally_without_location():
    # Regression: the old fallback accepted changed dimensions and no vacancy.
    plan = _gaas_cloud_fixture_plan()
    plan["operations"][0].update(miller=[1, 1, 0], layers=8, vacuum_gap_angstrom=15.0)
    plan["operations"][1]["repeat"] = [2, 2, 1]
    client = StubClient(output(plan))
    with pytest.raises(ValueError, match="空位.*编号"):
        propose_modeling("构建GaAs(001)表面，a=5.65325，6个晶面层，真空20Å，3×3×1超胞，并制作一个空位", client=client)
    assert client.calls == []


@pytest.mark.parametrize("field,replacement,reason", [
    ("miller", [1, 1, 0], "Miller"), ("layers", 8, "层数"),
    ("vacuum_gap_angstrom", 15.0, "真空"), ("repeat", [2, 2, 1], "重复"),
])
def test_fallback_cloud_cannot_change_explicit_surface_dimensions(field, replacement, reason):
    plan = _gaas_cloud_fixture_plan()
    plan["operations"][1 if field == "repeat" else 0][field] = replacement
    client = StubClient(output(plan))
    question = "为教学示范生成GaAs(001)表面模型，a=5.65325，6个晶面层，真空20Å，3*3"
    with pytest.raises(AIProviderError, match=reason):
        propose_modeling(question, client=client)
    assert len(client.calls) == 1
    assert "recognized_plan" not in client.calls[0][1]


def test_fallback_cloud_preserves_surface_values_and_executes_explicit_vacancy():
    plan = _gaas_cloud_fixture_plan()
    plan["operations"].append({"op": "delete", "selection": {"mode": "indices", "indices": [1]}})
    client = StubClient(output(plan))
    question = "为教学示范生成GaAs(001)表面模型，a=5.65325，6个晶面层，真空20Å，3*3，并在第1个原子处制作空位"
    proposal = propose_modeling(question, client=client)
    assert "recognized_plan" not in client.calls[0][1]
    structure = proposal.build()
    assert len(structure.sites) == 431
    assert structure.pbc == (True, True, False)
    assert structure.metadata["modeling_steps"][-1]["op"] == "delete"
    assert structure.metadata["modeling_steps"][-1]["before_atoms"] == 432


@pytest.mark.parametrize("location", ["第1个原子", "所选原子"])
def test_fallback_cloud_cannot_omit_vacancy_with_explicit_location(location):
    current = build_si_bulk()
    client = StubClient(output({"source": "current", "recipe": None,
                                "operations": [{"op": "supercell", "repeat": [2, 2, 1]}]}))
    with pytest.raises(AIProviderError, match="遗漏"):
        propose_modeling(f"请处理当前模型做2x2x1超胞，然后在{location}处制作空位",
                         current=current, selected_indices=[1], client=client)


def test_an_unrelated_fixed_atom_number_does_not_authorize_arbitrary_vacancy():
    client = StubClient()
    with pytest.raises(ValueError, match="编号"):
        propose_modeling("当前结构，固定第1个原子并制作一个空位", current=build_si_bulk(), client=client)
    assert not client.calls


def test_fallback_cloud_cannot_move_surface_repeat_before_cut():
    plan = _gaas_cloud_fixture_plan()
    plan["recipe"]["repeat"] = [3, 3, 1]
    plan["operations"].pop()
    client = StubClient(output(plan))
    with pytest.raises(AIProviderError, match="先后"):
        propose_modeling("为教学示范生成GaAs(001)表面模型，a=5.65325，6个晶面层，真空20Å，3*3", client=client)


@pytest.mark.parametrize("extra", ["选择As终止", "温度600K", "加外电场", "采用带电空位", "GaAs(111)A表面"])
def test_unimplemented_physical_qualifier_cannot_be_ignored_before_cloud(extra):
    client = StubClient(output(_gaas_cloud_fixture_plan()))
    with pytest.raises(ValueError, match="不能表达"):
        propose_modeling("为教学示范生成GaAs(001)表面模型，a=5.65325，6个晶面层，真空20Å，3*3，" + extra, client=client)
    assert not client.calls


def test_unparsed_surface_layer_definition_requires_explicit_equivalent_layers():
    client = StubClient(output(_gaas_cloud_fixture_plan()))
    with pytest.raises(ValueError, match="等价晶面层"):
        propose_modeling("构建GaAs(001)表面，a=5.65325，6层，真空20Å，3*3", client=client)
    assert not client.calls


def test_explicit_current_slab_two_dimensional_repeat_remains_available_through_cloud():
    current = build_si_slab()
    client = StubClient(output({"source": "current", "recipe": None,
                               "operations": [{"op": "supercell", "repeat": [2, 3, 1]}]}))
    proposal = propose_modeling("请处理当前模型，帮我做2*3超胞", current=current, client=client)
    assert len(proposal.build(current).sites) == len(current.sites) * 6


def test_negated_vacancy_with_an_explicit_site_cannot_become_a_delete():
    current = build_si_bulk()
    client = StubClient(output({"source": "current", "recipe": None,
                               "operations": [{"op": "delete", "selection": {"mode": "indices", "indices": [1]}}]}))
    with pytest.raises(AIProviderError, match="否定"):
        propose_modeling("请处理当前模型，不要在第1个原子处制作空位", current=current, client=client)


@pytest.mark.parametrize("parameter", ["a=5.6e1", "a=NaN", "a=inf", "a=5.65325，真空2e1Å"])
def test_numeric_notation_cannot_be_partially_read_and_replaced_by_a_cloud_value(parameter):
    client = StubClient(output(_gaas_cloud_fixture_plan()))
    with pytest.raises(ValueError, match="有限十进制"):
        propose_modeling("构建GaAs(001)表面，" + parameter + "，6个晶面层，3*3", client=client)
    assert not client.calls


@pytest.mark.parametrize("constraint", ["别删除原子", "不要制作空位", "禁止固定原子", "不要切割表面", "不要设置真空20Å",
                                        "不删除原子", "不固定原子", "不做空位", "no vacancies"])
def test_negative_constraint_does_not_become_a_required_cloud_operation(constraint):
    current = build_si_bulk()
    plan = {"source": "current", "recipe": None,
            "operations": [{"op": "supercell", "repeat": [2, 2, 1]}]}
    client = StubClient(output(plan))
    question = "请处理当前模型，扩成2x2x1超胞，" + constraint
    proposal = propose_modeling(question, current=current, client=client)
    assert [operation.op for operation in proposal.plan.operations] == ["supercell"]
    assert proposal.question == question
    assert constraint in client.calls[0][1]["question"]
    assert len(proposal.build(current).sites) == len(current.sites) * 4


@pytest.mark.parametrize("negative", ["别删除第1个原子", "禁止删除第1个原子", "do not delete atom 1",
                                     "不删除第1个原子", "no vacancies at atom 1"])
def test_negative_constraint_still_forbids_a_model_added_operation(negative):
    current = build_si_bulk()
    plan = {"source": "current", "recipe": None,
            "operations": [{"op": "supercell", "repeat": [2, 2, 1]},
                           {"op": "delete", "selection": {"mode": "indices", "indices": [1]}}]}
    client = StubClient(output(plan))
    with pytest.raises(AIProviderError, match="否定"):
        propose_modeling("请处理当前模型，扩成2x2x1超胞，" + negative, current=current, client=client)


@pytest.mark.parametrize("layers", ["6个等价晶面层", "等价晶面层数=6", "layers=6", "ase_layers=6"])
def test_complete_equivalent_layer_terms_work_offline_and_bind_cloud_fallback(layers):
    question = "构建GaAs(001)表面，a=5.65325，" + layers + "，真空20Å，3×3超胞"
    offline = propose_modeling(question)
    assert offline.plan.operations[0].layers == 6
    client = StubClient(output(_gaas_cloud_fixture_plan()))
    cloud = propose_modeling(question.replace("构建", "请帮我做个", 1), client=client)
    assert cloud.plan.operations[0].layers == 6 and len(client.calls) == 1
    wrong = _gaas_cloud_fixture_plan()
    wrong["operations"][0]["layers"] = 2
    with pytest.raises(AIProviderError, match="层数"):
        propose_modeling(question.replace("构建", "请帮我做个", 1), client=StubClient(output(wrong)))


@pytest.mark.parametrize("negative", ["不要重构", "不允许重构", "无需吸附", "不钝化", "without reconstruction"])
def test_finite_negative_unsupported_geometry_keeps_valid_surface(negative):
    question = "构建GaAs(001)表面，a=5.65325，6个晶面层，真空20Å，" + negative
    proposal = propose_modeling(question)
    assert proposal.question == question
    assert [operation.op for operation in proposal.plan.operations] == ["cleave"]
    assert len(proposal.build().sites) == 48


@pytest.mark.parametrize("suffix", ["重构", "不要重构并添加原子", "不允许重构但要钝化"])
def test_negative_clause_cannot_erase_an_affirmative_unsupported_request(suffix):
    with pytest.raises(ValueError, match="不支持"):
        propose_modeling("GaAs(001)表面，a=5.65325，6个晶面层，真空20Å，" + suffix)


@pytest.mark.parametrize("facet", ["(0001)", "(1,0,-1,0)", "(10-10)", "(11-20)"])
def test_four_index_surface_notation_is_not_read_as_three_indices(facet):
    client = StubClient()
    with pytest.raises(ValueError, match="三个Miller指数"):
        propose_modeling(f"构建GaN{facet}表面，a=3.189，c=5.185，u=0.375，4个等价晶面层，真空20Å", client=client)
    assert client.calls == []


def test_primitive_si_surface_is_rejected_before_ai_can_replace_its_basis():
    client = StubClient()
    with pytest.raises(ValueError, match="常规晶胞"):
        propose_modeling("构建Si原胞(111)表面，6个等价晶面层，真空20Å", client=client)
    assert client.calls == []
    assert len(propose_modeling("构建Si原胞体相，a=5.43Å").build().sites) == 2
