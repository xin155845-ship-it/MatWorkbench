"""Monitoring must not submit jobs or mutate scientific results."""
from fastapi.testclient import TestClient

from matwork.backend.api import create_app
from matwork.backend.service import Service
from matwork.science.structures import build_si_bulk


class ReadOnlyRuntime:
    def __init__(self):
        self.calls = 0
        self.foreign = False

    def configure(self, settings):
        pass

    def monitor(self, identity):
        self.calls += 1
        return {'workflow_uuid': 'foreign' if self.foreign else identity, 'available': True,
                'observed_at': '2026-01-01T00:00:00+00:00',
                'files': {'engine.stdout': {'text': 'iteration # 1\n total energy = -10 Ry\n'}}}

    def submit(self, *args):
        raise AssertionError('Monitoring cannot submit')


def test_authenticated_monitor_cache_and_failed_identity_preserve_data(tmp_path, monkeypatch):
    runtime = ReadOnlyRuntime()
    service = Service(tmp_path, runtime=runtime)
    structure = build_si_bulk()
    record = {'id': 'fixture', 'workflow_uuid': 'workflow', 'structure_id': structure.id,
              'state': 'RUNNING', 'engine': 'qe', 'request': {}, 'read_only': False}
    monkeypatch.setattr(service, 'get_run', lambda identity: record.copy())
    monkeypatch.setattr(service, 'get_structure', lambda identity: structure)
    client = TestClient(create_app(service, token='test-token-protocol-fixture'))
    assert client.get('/runs/fixture/monitor').status_code == 401
    headers = {'Authorization': 'Bearer test-token-protocol-fixture'}
    first = client.get('/runs/fixture/monitor', headers=headers).json()
    assert first['energy_rows'][0]['energy_ry'] == -10
    assert client.get('/runs/fixture/monitor', headers=headers).json() == first
    assert runtime.calls == 1
    runtime.foreign = True
    service._monitor_cache['fixture'] = (0, first)
    second = client.get('/runs/fixture/monitor', headers=headers).json()
    assert second['stale'] and second['energy_rows'] == first['energy_rows']
    assert record['state'] == 'RUNNING' and 'result' not in record
    assert client.get('/structures/operations').status_code == 401
    catalog = client.get('/structures/operations', headers=headers).json()
    assert 'set_cell' in catalog['operations'] and 'CrystalDefinition' in catalog['schema']['$defs']


def test_restored_history_is_not_reconnected(tmp_path, monkeypatch):
    runtime = ReadOnlyRuntime()
    service = Service(tmp_path, runtime=runtime)
    monkeypatch.setattr(service, 'get_run', lambda identity: {
        'id': identity, 'state': 'SUCCEEDED', 'read_only': True, 'workflow_uuid': 'foreign-history'})
    assert not service.monitor('history')['available']
    assert runtime.calls == 0
