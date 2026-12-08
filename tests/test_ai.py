import pytest

from matwork.ai.planner import diagnose, plan
from matwork.science.structures import build_si_bulk


def test_plans_disclose_rules_and_do_not_execute_or_relax_physical_assumptions():
    structure = build_si_bulk()
    proposal = plan("比较Si表面吸附能并加速收敛", structure)
    assert proposal["mode"] == "rules"
    assert proposal["structure_id"] == structure.id
    assert proposal["automatic_execution"] is False
    assert any("参考态" in line for line in proposal["cautions"])
    assert plan("Si MD", structure)["steps"][0].startswith("检查Si")
    with pytest.raises(ValueError):
        plan(" ")


def test_diagnostics_keep_protected_fields_and_no_automatic_patch():
    report = diagnose("qe", "convergence NOT achieved after 100 iterations\nCannot allocate memory")
    assert {s["code"] for s in report["suggestions"]} == {"SCF_NOT_CONVERGED", "MEMORY"}
    assert report["patch"] == {}
    assert "conv_thr_ry" in report["protected_fields"]
    assert "pseudopotentials" in report["protected_fields"]
    assert all(s["requires_review"] for s in report["suggestions"])
    assert report["suggestions"][0]["evidence"] == ["convergence NOT achieved after 100 iterations"]
    with pytest.raises(ValueError):
        diagnose("unsupported", "log")


def test_diagnostic_nan_rule_does_not_flag_nanostructure_as_numeric_failure():
    assert diagnose("qe", "Calculating Si nanostructure")["suggestions"][0]["code"] == "REVIEW_LOG"
    assert diagnose("lammps", "Step Temp\n100 NaN")["suggestions"][0]["code"] == "UNSTABLE_STRUCTURE"
