"""Shipped scientific assets: identity, units, compatibility, and API provenance."""
import hashlib

import pytest
from fastapi.testclient import TestClient

from matwork.backend.api import create_app
from matwork.backend.service import Service
from matwork.models import QESettings, WorkflowRequest
from matwork.science.assets import inspect_model_asset
from matwork.science.library import canonical_functional, catalog, matched_ids, verified_item
from matwork.science.structures import build_si_bulk


def test_all_distributed_files_match_upstream_identity_and_format():
    records = catalog()['items']
    assert len(records) >= 145
    assert {'PBE', 'PBESOL', 'PW'} <= {item.get('functional') for item in records}
    assert len({item['id'] for item in records}) == len(records)
    for item in records:
        _, path = verified_item(item['id'])
        inspected = inspect_model_asset(path, item['kind'], item['element'])
        if item['kind'] == 'pseudopotential':
            assert hashlib.md5(path.read_bytes()).hexdigest() == item['upstream_md5']
            assert canonical_functional(inspected['functional']) == item['functional']
            assert inspected['pseudo_type'] in {'NC', 'PAW', 'US', 'USPP'}
            if item['cutoff_hints_ry'].get('normal'):
                effective = next(record for record in records if record['id'] == inspected['builtin_library_id'])
                assert inspected['wfc_cutoff_ry'] == effective['cutoff_hints_ry']['normal']
                assert inspected['rho_cutoff_ry'] == effective.get('rho_cutoff_ry', 4 * inspected['wfc_cutoff_ry'])
        else:
            assert inspected['units'] == 'metal'


def test_library_verification_rejects_corruption_before_any_import(tmp_path, monkeypatch):
    import matwork.science.library as library
    item = next(item for item in catalog()['items'] if item['element'] == 'Ga' and item['functional'] == 'PBE')
    target = tmp_path / item['path']
    target.parent.mkdir(parents=True)
    original = verified_item(item['id'])[1].read_bytes()
    target.write_bytes(b'X' + original[1:])
    monkeypatch.setattr(library, 'library_root', lambda: tmp_path)
    with pytest.raises(ValueError, match='校验失败'):
        verified_item(item['id'])
    with pytest.raises(ValueError, match='不存在'):
        verified_item('../../private')


def test_authenticated_import_is_idempotent_and_xc_mismatch_blocks_preview(tmp_path):
    service = Service(tmp_path)
    client = TestClient(create_app(service, token='fixture-builtin-library-token'))
    headers = {'Authorization': 'Bearer fixture-builtin-library-token'}
    assert client.get('/library').status_code == 401
    assert len(client.get('/library', headers=headers).json()['items']) >= 145
    identity = 'nc-sr-05_pbe_standard-Si'
    response = client.post('/library/import', headers=headers, json={'ids': [identity]})
    assert response.status_code == 200
    asset = response.json()[0]['asset']
    assert asset['metadata']['builtin_library']['id'] == identity
    assert service.import_library([identity])[0]['asset']['id'] == asset['id']
    assert len(service.list_assets()) == 1
    project = service.create_project('Library compatibility fixture')
    structure = service.save_structure(project['id'], build_si_bulk())
    request = WorkflowRequest(project_id=project['id'], structure_id=structure.id, engine='qe',
                              qe=QESettings(pseudopotentials={'Si': asset['id']}))
    assert not [check for check in service.preview(request).checks if check.level == 'error']
    request.qe.functional = 'PBESOL'
    assert any('不一致' in check.message for check in service.preview(request).checks if check.level == 'error')
    assert service.list_runs() == []


def test_matching_does_not_substitute_normal_hydrogen_for_fractional_passivation():
    structure = build_si_bulk()
    structure.sites[0].symbol = 'H'
    structure.sites[0].species_label = 'H1'
    mapping, missing = matched_ids(structure, 'PBE')
    assert 'H1' not in mapping and any('H1' in value for value in missing)
    assert mapping['Si'] == 'nc-sr-05_pbe_standard-Si'


def test_gallium_validated_hartree_hint_converts_to_rydberg():
    _, path = verified_item('nc-sr-05_pbe_standard-Ga')
    data = inspect_model_asset(path, 'pseudopotential', 'Ga')
    assert data['wfc_cutoff_ry'] == 80  # Official normal hint is 40Ha.
    assert data['rho_cutoff_ry'] == 320
    assert data['cutoff_source'].startswith('PseudoDojo validation')


def test_periodic_coverage_and_explicit_family_selection():
    from ase.data import chemical_symbols
    info = catalog()
    assert len(info['coverage']) == 118
    assert info['coverage'][-1]['element'] == 'Og'
    assert {item['element'] for item in info['items'] if item['id'].startswith('sssp-1.3.0-pbe-')} == set(chemical_symbols[1:104])
    structure = build_si_bulk()
    mapping, missing = matched_ids(structure, 'PBE', family='sssp')
    assert mapping == {'Si': 'sssp-1.3.0-pbe-efficiency-Si'} and not missing
    chosen, _ = matched_ids(structure, 'PBE', selected_ids=set(mapping.values()))
    assert chosen == mapping
    with pytest.raises(ValueError, match='多个赝势'):
        matched_ids(structure, 'PBE', selected_ids={'nc-sr-05_pbe_standard-Si', mapping['Si']})
