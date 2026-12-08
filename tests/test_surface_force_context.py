import pytest

from matwork.models import ParsedResult
from matwork.science.parsers import annotate_mobile_forces


def test_mobile_force_excludes_fixed_components_but_preserves_reaction_forces():
    result = ParsedResult(engine="qe", max_force_ev_a=99.1,
                          metadata={"forces_ev_a": [[99, 2, 3], [4, 88, 0], [0, 0, 5]]})
    annotate_mobile_forces(result, [[True, True, True], [False, True, False], [False, False, False]])
    assert result.metadata["max_mobile_force_ev_a"] == 5
    assert result.metadata["max_mobile_force_component_ev_a"] == 5
    assert result.max_force_ev_a == 99.1
    assert result.metadata["forces_ev_a"][0][0] == 99


@pytest.mark.parametrize("masks", [[[True, False, False]], [[0, 0, 0], [0, 0, 0]]])
def test_invalid_constraint_context_does_not_invent_mobile_force(masks):
    result = ParsedResult(engine="qe", metadata={"forces_ev_a": [[1, 0, 0], [0, 2, 0]]})
    annotate_mobile_forces(result, masks)
    assert "max_mobile_force_ev_a" not in result.metadata
    assert result.warnings
