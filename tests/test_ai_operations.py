"""Offline rule provenance, actual builder calls and adversarial AI contracts."""
import threading
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from matwork.ai.connections import AICancelled
from matwork.ai.operations import (
    apply_qe_advice,
    diagnose_qe_convergence,
    propose_structure,
    research_goal_locks,
    suggest_qe_parameters,
)
from matwork.ai.provider import AIProviderError
from matwork.ai.research import ResearchBundle, ResearchEvidence
from matwork.models import QESettings
from matwork.science.convergence import (
    ConvergencePoint,
    assess_convergence,
    convergence_fingerprint,
    settings_for_point,
)
from matwork.science.structures import build_si_bulk


def bundle():
    return ResearchBundle(query="fixture", sent_to=[], retrieved_at="fixture",
        evidence=[ResearchEvidence(source_id="official_qe", title="QE fixture", url="https://example.invalid",
            kind="official_manual", retrieved_at="fixture", excerpt="ecutwfc is the kinetic energy cutoff in Ry.",
            provenance="mock official excerpt, not live research")])


class StubClient:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def generate_json(self, task, payload, response_schema, **kwargs):
        self.calls.append((task, payload, kwargs))
        return SimpleNamespace(value=response_schema.model_validate(self.output), provider="fixture-provider",
                               model="fixture-model")


@pytest.mark.parametrize("goal,locked", [
    ("帮我算快点，别改截断能", {"ecutwfc_ry", "ecutrho_ry"}),
    ("保持k点网格不变，固定混合因子", {"kpoints", "mixing_beta"}),
    ("不要修改波函数截断能", {"ecutwfc_ry"}),
    ("请保持电荷密度截断不变", {"ecutrho_ry"}),
    ("do not change electron_maxstep", {"electron_maxstep"}),
    ("不要降低截断能，不要固定k点", set()),
])
def test_research_goal_explicit_keep_unchanged_constraints(goal, locked):
    assert research_goal_locks(goal) == locked


def test_research_goal_and_visible_locks_are_both_sent_to_provider():
    client = StubClient({"summary": "No evidence for a change", "suggestions": [], "cautions": []})
    goal = "先找Si计算参数，不要修改截断能"
    suggest_qe_parameters(bundle(), QESettings(), build_si_bulk(), client=client,
                          goal=goal, locked_fields=["kpoints"])
    payload = client.calls[0][1]
    assert payload["confirmed_research_goal"] == goal
    assert set(payload["locked_fields"]) == {"ecutwfc_ry", "ecutrho_ry", "kpoints"}


def test_research_goal_locks_apply_to_offline_header_suggestions():
    settings = QESettings(ecutwfc_ry=30, ecutrho_ry=240)
    advice = suggest_qe_parameters(bundle(), settings, build_si_bulk(),
        {"Si": {"element": "Si", "wfc_cutoff_ry": 40., "rho_cutoff_ry": 320.}},
        goal="保持截断能不变")
    assert advice.suggestions == []


def test_provider_cannot_override_a_research_goal_lock():
    client = StubClient({"summary": "fixture", "suggestions": [{"field": "ecutwfc_ry", "after": 50.,
        "reason": "fixture", "source_ids": ["official_qe"],
        "evidence_quotes": ["ecutwfc is the kinetic energy cutoff in Ry."]}], "cautions": []})
    with pytest.raises(AIProviderError, match="锁定"):
        suggest_qe_parameters(bundle(), QESettings(), build_si_bulk(), client=client, goal="别改波函数截断能")


def test_offline_one_sentence_build_is_reviewable_and_no_fake_ai():
    proposal = propose_structure("建立Si金刚石体相，2×2×2超胞，晶格常数5.43Å")
    assert proposal.mode == "deterministic_rule" and proposal.automatic_execution is False
    assert proposal.recipe.repeat == [2, 2, 2]
    struct = proposal.build()
    assert len(struct.sites) == 64 and not struct.metadata["optimized"]
    assert struct.metadata["recipe_provenance"]["mode"] == "deterministic_rule"
    surface = propose_structure("Si(001) slab layers=8 vacuum=15 2x2x1")
    assert len(surface.build().sites) == 32
    assert surface.recipe.vacuum_gap_angstrom == 15


@pytest.mark.parametrize("question", ["生成Si(111)表面", "Si bulk 随便插入一个空位", "build GaN", "Si bulk + copper",
    "Si bulk a=5.4 a=5.5", "Si bulk `import os`", "Si bulk 将所有原子换成铅"])
def test_offline_parser_refuses_unsupported_or_unconsumed_intent(question):
    with pytest.raises(ValueError):
        propose_structure(question)


def test_model_recipe_contract_and_explicit_compound_parameters():
    output = {"recipe": {"kind": "bulk", "material": "GaAs", "crystal": "zincblende", "a_angstrom": 5.65},
              "assumptions": ["unrelaxed crystal"], "refusal": None}
    client = StubClient(output)
    result = propose_structure("GaAs zincblende a=5.65", client=client)
    assert result.mode == "fixture-provider" and result.model == "fixture-model"
    assert len(result.build().sites) == 8 and client.calls[0][2]["scopes"] == {"question"}
    with pytest.raises(AIProviderError, match="显式"):
        propose_structure("GaAs zincblende", client=client)
    client.output["recipe"]["arbitrary_code"] = "run"
    with pytest.raises(ValidationError):
        propose_structure("GaAs zincblende a=5.65", client=client)


def test_parameter_research_uses_actual_header_recommendations_and_partial_apply():
    settings = QESettings()
    advice = suggest_qe_parameters(bundle(), settings, build_si_bulk(),
        {"Si": {"element": "Si", "wfc_cutoff_ry": 60.0, "rho_cutoff_ry": 480.0}})
    assert advice.mode == "deterministic_rule" and len(advice.suggestions) == 2
    assert all(s.origin == "upf_metadata" for s in advice.suggestions)
    result = apply_qe_advice(settings, advice, ["ecutrho_ry"])
    assert result.ecutrho_ry == 480 and result.ecutwfc_ry == 40 and settings.ecutrho_ry == 320
    with pytest.raises(ValueError, match="锁定"):
        apply_qe_advice(settings, advice, ["ecutrho_ry"], locked_fields=["ecutrho_ry"])
    with pytest.raises(ValueError, match="改变"):
        apply_qe_advice(QESettings(total_charge=1), advice, ["ecutrho_ry"])


def test_model_parameter_source_and_protected_field_checks():
    output = {"summary": "fixture recommendation", "suggestions": [{"field": "ecutwfc_ry", "after": 60.0,
        "reason": "test cutoff convergence", "source_ids": ["official_qe"],
        "evidence_quotes": ["ecutwfc is the kinetic energy cutoff in Ry."]}], "cautions": []}
    client = StubClient(output)
    advice = suggest_qe_parameters(bundle(), QESettings(), build_si_bulk(), client=client)
    assert advice.suggestions[0].origin == "llm"
    assert apply_qe_advice(QESettings(), advice, ["ecutwfc_ry"]).ecutwfc_ry == 60
    output["suggestions"][0]["source_ids"] = ["fabricated_source"]
    with pytest.raises(AIProviderError, match="来源"):
        suggest_qe_parameters(bundle(), QESettings(), build_si_bulk(), client=client)
    output["suggestions"][0]["field"] = "conv_thr_ry"
    with pytest.raises(ValidationError):
        suggest_qe_parameters(bundle(), QESettings(), build_si_bulk(), client=client)


def test_locked_recommendation_rejected_and_missing_evidence_not_invented():
    advice = suggest_qe_parameters(bundle(), QESettings(), build_si_bulk())
    assert advice.suggestions == [] and "不足" in advice.summary
    advice = suggest_qe_parameters(bundle(), QESettings(), build_si_bulk(),
        {"Si": {"element": "Si", "wfc_cutoff_ry": 60.0}}, locked_fields=["ecutwfc_ry"])
    assert advice.suggestions == []


def test_research_model_receives_scientific_context_without_local_paths_or_private_asset_metadata():
    settings = QESettings(pseudopotentials={"Si": "D:/private-project/secret/Si.UPF"}, pseudo_dir="D:/private/pseudo")
    client = StubClient({"summary": "insufficient evidence", "suggestions": [], "cautions": []})
    suggest_qe_parameters(bundle(), settings, build_si_bulk(), {"Si": {"element": "Si", "wfc_cutoff_ry": 50.,
        "path": "D:/private/path", "private_notes": "never-transmit-fixture"}}, client=client)
    payload = str(client.calls[0][1])
    assert "D:/private" not in payload and "never-transmit-fixture" not in payload
    assert "pseudo_dir" not in payload and "pseudopotentials" not in client.calls[0][1]["settings"]
    assert client.calls[0][2]["scopes"] == {"question", "parameters", "structure_summary", "research_metadata"}


def test_manually_edited_kpoints_still_require_pbc_and_original_structure():
    from matwork.science.structures import build_si_slab
    struct = build_si_slab()
    settings = QESettings(kpoints=(4, 4, 1))
    output = {"summary": "k grid fixture", "suggestions": [{"field": "kpoints", "after": [6, 6, 1],
        "reason": "grid test", "source_ids": ["official_qe"],
        "evidence_quotes": ["ecutwfc is the kinetic energy cutoff in Ry."]}], "cautions": []}
    advice = suggest_qe_parameters(bundle(), settings, struct, client=StubClient(output))
    with pytest.raises(ValueError, match="必须提供"):
        apply_qe_advice(settings, advice, ["kpoints"])
    assert apply_qe_advice(settings, advice, ["kpoints"], structure=struct).kpoints == (6, 6, 1)
    item = advice.suggestions[0].model_copy(update={"after": [6, 6, 3]})
    modified = advice.model_copy(update={"suggestions": [item]})
    with pytest.raises(ValueError, match="手工修改"):
        apply_qe_advice(settings, modified, ["kpoints"], structure=struct)
    item = item.model_copy(update={"origin": "user_edit"})
    modified = advice.model_copy(update={"suggestions": [item]})
    with pytest.raises(ValueError, match="真空方向"):
        apply_qe_advice(settings, modified, ["kpoints"], structure=struct)
    with pytest.raises(ValueError, match="所选结构已改变"):
        apply_qe_advice(settings, advice, ["kpoints"], structure=build_si_bulk())


def test_scf_trial_preserves_physics_and_precision_and_is_bounded():
    settings = QESettings(total_charge=1, functional="PBE", conv_thr_ry=1e-10)
    advice = diagnose_qe_convergence(settings, "convergence NOT achieved after 100 iterations")
    assert {s.field for s in advice.suggestions} == {"mixing_beta", "electron_maxstep"}
    changed = apply_qe_advice(settings, advice, [s.field for s in advice.suggestions])
    assert changed.mixing_beta == .15 and changed.electron_maxstep == 200
    for key in set(QESettings.model_fields) - {"mixing_beta", "electron_maxstep"}:
        assert getattr(changed, key) == getattr(settings, key)
    assert diagnose_qe_convergence(settings, "convergence NOT achieved\nconvergence has been achieved").suggestions == []
    assert diagnose_qe_convergence(QESettings(mixing_beta=.05, electron_maxstep=1000), "convergence NOT achieved").suggestions == []


def test_cancelled_operation_never_returns_proposal():
    event = threading.Event()
    event.set()
    with pytest.raises(AICancelled):
        propose_structure("Si bulk", cancel_event=event)


def points():
    struct = build_si_bulk(cubic=False)
    settings = QESettings()
    return [ConvergencePoint(value=float(cutoff), energy_ev=energy, atom_count=2, scf_converged=True,
        execution_complete=True, structure_id=struct.id,
        settings_fingerprint=convergence_fingerprint(settings_for_point(settings, "ecutwfc_ry", float(cutoff)), struct),
        job_id=f"real-fixture-job-{cutoff}") for cutoff, energy in [(30, -20.0), (40, -20.001), (50, -20.0015)]]


def test_true_energy_convergence_requires_two_consecutive_differences():
    actual = points()
    assert not assess_convergence(actual[:2], .001).converged
    verdict = assess_convergence(actual, .001)
    assert verdict.converged and verdict.selected_value == 50
    assert verdict.deltas_ev_atom == pytest.approx([.0005, .00025])
    assert not assess_convergence(actual, .0001).converged
    actual[-1] = actual[-1].model_copy(update={"scf_converged": False})
    assert not assess_convergence(actual, .001).converged


def test_convergence_cannot_mix_structures_parameters_or_fake_duplicate_jobs():
    for update in ({"structure_id": "other"}, {"settings_fingerprint": "a" * 64}, {"atom_count": 4},
                   {"job_id": "real-fixture-job-30"}, {"value": 35.0}):
        actual = points()
        actual[-1] = actual[-1].model_copy(update=update)
        assert not assess_convergence(actual, .001).converged
