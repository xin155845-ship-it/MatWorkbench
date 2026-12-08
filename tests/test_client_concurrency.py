"""An API client is shared by independent desktop worker threads."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from matwork.backend.client import BackendClient


def test_parallel_first_requests_do_not_replace_live_connection(tmp_path, monkeypatch):
    client = BackendClient(tmp_path, start=False)
    barrier = threading.Barrier(6)
    connections = []

    class Response:
        is_error = False

        def json(self):
            return {'ok': True}

    class Transport:
        def request(self, *_args, **_kwargs):
            time.sleep(.02)
            return Response()

    def connect():
        with client._lock:
            connections.append(1)
            time.sleep(.03)
            client._http = Transport()

    monkeypatch.setattr(client, '_connect_or_start', connect)

    def request():
        barrier.wait(timeout=5)
        return client._request('GET', '/system/identity')

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(lambda _: request(), range(6)))
    assert results == [{'ok': True}] * 6
    assert len(connections) == 1
