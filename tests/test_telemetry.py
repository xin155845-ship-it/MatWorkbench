"""Synthetic partial-output tests; none of these fixtures is scientific evidence."""
import io
from types import SimpleNamespace

import numpy as np
import pytest

from matwork.models import Site, Structure
from matwork.science.telemetry import energy_export, md_frame, qe_energy_rows, snapshot
from matwork.telemetry_worker import LIMIT, collect, excerpt


def atom():
    return Structure(cell=((10, 0, 0), (0, 10, 0), (0, 0, 10)), sites=[Site(symbol="Al", position=(1, 2, 3))])


def test_live_qe_partial_frame_retains_complete_observation_not_convergence():
    text = '''iteration # 1
 total energy = -10.0 Ry
 estimated scf accuracy < 0.002 Ry
ATOMIC_POSITIONS (angstrom)
Al 2 3 4
iteration # 2
ATOMIC_POSITIONS (angstrom)
Al 2
'''
    raw = {"available": True, "files": {"engine.stdout": {"text": text}}}
    run = {"id": "fixture", "engine": "qe", "state": "RUNNING", "request": {"qe": {"calculation": "relax"}}}
    value = snapshot(raw, run, atom())
    assert value['structure']['sites'][0]['position'] == [2, 3, 4]
    assert value['structure']['cell'] == [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
    assert value['structure']['metadata']['optimized'] is False
    assert value['progress_percent'] is None
    assert value['iteration'] == 2
    assert len(value['series']['energy_ev']) == 1
    assert 'result' not in value


def test_wrong_species_cannot_replace_live_atoms():
    raw = {"files": {"engine.stdout": {"text": 'ATOMIC_POSITIONS (angstrom)\nGa 2 3 4\n'}}}
    run = {"id": "fixture", "engine": "qe", "state": "RUNNING", "request": {"qe": {"calculation": "relax"}}}
    assert snapshot(raw, run, atom())['structure'] is None


def test_energy_rows_pair_residuals_reset_deltas_and_export_provenance():
    import csv
    import json

    from ase.units import Rydberg
    rows = qe_energy_rows('''iteration # 1
 total energy = -10.0 Ry
 estimated scf accuracy < 0.002 Ry
iteration # 2
 ! total energy = -10.1 Ry
iteration # 1
 total energy = -11.0 Ry
 estimated scf accuracy < 0.004 Ry
''')
    assert rows[0]['scf_error_ry'] == .002
    assert rows[1]['scf_error_ry'] is None
    assert rows[1]['kind'] == 'scf_final_output'
    assert rows[1]['delta_energy_ev'] == pytest.approx(-.1 * Rydberg)
    assert rows[2]['delta_energy_ev'] is None and rows[2]['scf_cycle_in_excerpt'] == 2
    value = {'run_id': 'synthetic', 'engine': 'qe', 'energy_rows': rows, 'truncated': True}
    exported = list(csv.DictReader(io.StringIO(energy_export(value, 'csv'))))
    assert len(exported) == 3 and exported[-1]['run_id'] == 'synthetic'
    assert json.loads(energy_export(value, 'json'))['truncated'] is True
    assert 'scf_iteration' in energy_export(value)


def test_tail_is_bounded_and_does_not_begin_with_chopped_numeric_row():
    value = excerpt(io.BytesIO(b'HEAD\n' + b'1 2 3\n' * LIMIT))
    assert value['truncated'] and len(value['text'].encode()) <= LIMIT
    assert value['text'].startswith('1 2 3\n')
    assert value['header'].startswith('HEAD\n')


def test_md_reads_last_complete_frame_and_rejects_duplicate_ids():
    frame = '''ITEM: TIMESTEP
100
ITEM: NUMBER OF ATOMS
1
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS id type x y z ix iy iz
1 1 3 4 5 0 0 0
'''
    result = md_frame(frame + 'ITEM: TIMESTEP\n200\nITEM: NUMBER OF ATOMS\n', atom())
    assert result['step'] == 100 and result['positions_angstrom'] == [[3, 4, 5]]
    assert np.linalg.det(result['cell_angstrom']) == pytest.approx(1000)
    assert md_frame(frame.replace('1 1 3 4 5', '2 1 3 4 5'), atom()) is None


def test_reader_never_treats_foreign_workflow_as_matwork():
    with pytest.raises(ValueError, match='MatWorkbench'):
        collect(SimpleNamespace(label='foreign'))


def test_local_reader_uses_aiida_29_computer_properties(tmp_path):
    (tmp_path / 'engine.stdout').write_text('actual fixture output')
    class Outputs(dict):
        def __getattr__(self, key):
            return self[key]
    computer = SimpleNamespace(transport_type='core.local', hostname='localhost')
    folder = SimpleNamespace(computer=computer, get_remote_path=lambda: str(tmp_path))
    calc = SimpleNamespace(process_type='aiida.calculations:matwork.raw', uuid='calc', outputs=Outputs(remote_folder=folder))
    node = SimpleNamespace(label='matwork:fixture', called=[calc], uuid='workflow', is_terminated=False)
    result = collect(node)
    assert result['available'] and result['source'] == 'active_calcjob_directory'
    assert result['files']['engine.stdout']['text'] == 'actual fixture output'
    computer.transport_type = 'core.ssh'
    assert collect(node)['available'] is False
