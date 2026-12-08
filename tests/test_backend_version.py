"""Authenticated version mismatches never start a competing backend."""
import json

import pytest


def test_old_backend_is_rejected_but_can_be_safely_stopped(tmp_path, monkeypatch):
    import httpx

    from matwork.backend import client as module

    (tmp_path / "api.token").write_text("test-only-token-" * 4)
    (tmp_path / "endpoint.json").write_text(json.dumps({"port": 28542}))
    identities = []

    class Connection:
        def __init__(self, **kwargs):
            self.closed = False
            identities.append(self)

        def get(self, *args, **kwargs):
            return httpx.Response(200, request=httpx.Request("GET", "http://127.0.0.1/system/identity"),
                                  json={"version": "0.0.0", "data_identity": module.data_identity(tmp_path)})

        def close(self):
            self.closed = True

    monkeypatch.setattr(module.httpx, "Client", Connection)
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: pytest.fail("Must not launch second backend"))
    with pytest.raises(module.BackendVersionMismatch, match="后台"):
        module.BackendClient(tmp_path)
    assert identities[0].closed
    maintenance = module.BackendClient(tmp_path, start=False, allow_version_mismatch=True)
    assert maintenance._connect()
    maintenance.close()
    assert identities[-1].closed
