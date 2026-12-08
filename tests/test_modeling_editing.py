import numpy as np
import pytest

from matwork.models import Site, Structure
from matwork.science.modeling import execute_plan, measure_selection, operation_catalog


def structure():
    return Structure(cell=((15, 0, 0), (0, 15, 0), (0, 0, 15)), pbc=(False, False, False),
                     sites=[Site(symbol='Ga', position=(2, 0, 0)), Site(symbol='As', position=(0, 2, 0))])


def edit(source, *ops):
    return execute_plan({'source': 'current', 'operations': list(ops)}, source)


def test_rotate_preserves_distances_ids_and_original_then_copy_creates_new_ids():
    original = structure()
    before = original.model_dump_json()
    result = edit(original, {'op': 'rotate', 'selection': {'mode': 'all'}, 'axis': [0., 0., 1.],
                            'angle_degrees': 90., 'center_angstrom': [0., 0., 0.]})
    assert np.allclose(result.sites[0].position, (0, 2, 0), atol=1e-12)
    assert measure_selection(result, [0, 1])['value'] == pytest.approx(np.sqrt(8))
    assert [s.atom_id for s in result.sites] == [s.atom_id for s in original.sites]
    copied = edit(result, {'op': 'copy_atoms', 'selection': {'mode': 'all'}, 'delta_angstrom': [0., 0., 3.]})
    assert len(copied.sites) == len({s.atom_id for s in copied.sites}) == 4
    assert original.model_dump_json() == before


def test_add_position_cell_preview_and_invalid_geometry_rollback():
    original = structure()
    value = edit(original, {'op': 'add_atom', 'element': 'Al', 'position_angstrom': [4., 4., 4.]},
                 {'op': 'set_position', 'index': 3, 'position_angstrom': [4., 4., 5.]},
                 {'op': 'set_cell', 'cell_angstrom': [[30.,0.,0.],[0.,30.,0.],[0.,0.,30.]], 'scale_atoms': True})
    assert value.sites[2].position == (8, 8, 10)
    assert value.parent_id == original.id
    with pytest.raises(ValueError):
        edit(original, {'op': 'add_atom', 'element': 'Al', 'position_angstrom': [2., 0., 0.]})
    assert len(original.sites) == 2
    assert 'rotate' in operation_catalog()['operations']


def test_substitution_clears_element_specific_species_label():
    original = structure()
    original.sites[0].species_label = 'GaA'
    result = edit(original, {'op': 'substitute', 'selection': {'mode': 'indices', 'indices': [1]}, 'element': 'Al'})
    assert result.sites[0].symbol == 'Al' and result.sites[0].species_label is None


def test_custom_zincblende_matches_known_conventional_stoichiometry_and_symmetry():
    definition = {'name': 'GaAs晶体测试', 'spacegroup': 216, 'cell_parameters': [5.65, 5.65, 5.65, 90., 90., 90.],
                  'basis': [{'element': 'Ga', 'fractional': [0., 0., 0.]},
                            {'element': 'As', 'fractional': [.25, .25, .25]}]}
    result = execute_plan({'source': 'definition', 'definition': definition})
    assert len(result.sites) == 8
    assert sorted(s.symbol for s in result.sites) == ['As'] * 4 + ['Ga'] * 4
    assert result.metadata['spacegroup'] == 216
    definition['cell_parameters'][0] = 6.
    with pytest.raises(ValueError, match='对称性'):
        execute_plan({'source': 'definition', 'definition': definition})
