import httpx
import pytest
from fastapi.testclient import TestClient

import gateway


@pytest.mark.parametrize("path", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [False, True])
def test_forwards_to_backend_path(monkeypatch, path, stream):
    seen = []

    def backend(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    upstream = httpx.AsyncClient(base_url="http://vllm/v1", transport=httpx.MockTransport(backend))
    monkeypatch.setattr(gateway, "_upstream", upstream)
    monkeypatch.setattr(gateway, "_buckets", {})

    r = TestClient(gateway.app).post(
        path, json={"stream": stream}, headers={"Authorization": "Bearer tenant-a-key"}
    )

    assert r.status_code == 200
    assert seen == [path]
