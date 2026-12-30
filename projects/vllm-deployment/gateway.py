"""M5 multi-tenant gateway in front of vLLM.

One vLLM backend, many tenants. This FastAPI app is the trust boundary: it
authenticates each caller, isolates their prefix cache, and rate-limits them,
then forwards to the backend. It is where the two blog-post mitigations live as
real code.

Run it in front of your backend (BASE_URL):

    uvicorn gateway:app --port 9000

Then point tools at the gateway and pass a tenant key:

    GATEWAY_URL=http://localhost:9000/v1 TENANT_KEY=tenant-a-key python client.py "hi"
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
import hashlib

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

load_dotenv()

BACKEND = os.environ.get("BASE_URL", "http://localhost:8000/v1")
BACKEND_KEY = os.environ.get("API_KEY", "dev-key-change-me")

# Tenant registry: gateway API key -> tenant id. In real life this is a DB / auth
# provider; a dict is fine for the project. Give each tenant a distinct key.
TENANTS: dict[str, str] = {
    "tenant-a-key": "tenant-a",
    "tenant-b-key": "tenant-b",
}

_SALT_SECRET = os.environ.get("CACHE_SALT_SECRET", "dev-salt-change-me")

# Per-tenant limit: tokens (requests) per second, with a burst bucket.
RATE_PER_SEC = 5.0
BURST = 10.0

app = FastAPI(title="multi-tenant vLLM gateway")
_upstream = httpx.AsyncClient(
    base_url=BACKEND,
    timeout=120.0,
    headers={"Authorization": f"Bearer {BACKEND_KEY}"},
    # vLLM closes idle connections after 5 s, so drop ours first.
    limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=4),
)


@dataclass
class Bucket:
    """Token bucket for one tenant."""
    tokens: float = BURST
    last: float = field(default_factory=time.monotonic)


_buckets: dict[str, Bucket] = {}
# Gateway-side counters (per-tenant request counts, 429s) exposed at /metrics.
_metrics: dict[str, int] = {}


def authenticate(authorization: str | None) -> str:
    """Map the incoming `Authorization: Bearer <key>` header to a tenant id.

    Raises HTTPException(401, "unknown tenant") when the header is missing or the
    key is not in TENANTS.
    """
    if authorization is None:
      raise HTTPException(status_code=401, detail="unknown tenant")
    authorization_without_prefix = authorization.removeprefix("Bearer ").strip()
    if TENANTS.get(authorization_without_prefix, None) is None:
        raise HTTPException(status_code=401, detail="unknown tenant")
    return TENANTS[authorization_without_prefix]


def enforce_rate_limit(tenant: str) -> None:
    """Per-tenant token-bucket rate limit.

    Refills the tenant's bucket at RATE_PER_SEC (capped at BURST), then spends one
    token; raises HTTPException(429, "rate limited") when the bucket is empty.
    This is the SchedulerDoS mitigation: it stops one tenant monopolising the
    shared token budget of the backend.
    """
    now = time.monotonic()
    b = _buckets.setdefault(tenant, Bucket())
    b.tokens = min(BURST, b.tokens + (now - b.last) * RATE_PER_SEC)
    b.last = now
    if b.tokens < 1:
        bump(f"429:{tenant}")
        raise HTTPException(status_code=429, detail="rate limited")
    b.tokens -= 1 


def apply_cache_salt(body: dict, tenant: str) -> dict:
    """Isolate this tenant's prefix cache.

    Overwrites body["cache_salt"] with a stable per-tenant secret so no two tenants
    ever share cached KV blocks (the PrefixCacheLeak mitigation). Any caller-supplied
    cache_salt is discarded.
    """
    body["cache_salt"] = hashlib.sha256(f"{_SALT_SECRET}:{tenant}".encode()).hexdigest()
    return body


def bump(metric: str) -> None:
    _metrics[metric] = _metrics.get(metric, 0) + 1


@app.post("/v1/chat/completions")
@app.post("/v1/completions")
async def proxy(request: Request, authorization: str | None = Header(default=None)):
    tenant = authenticate(authorization)
    enforce_rate_limit(tenant)
    bump(f"requests:{tenant}")

    body = await request.json()
    body = apply_cache_salt(body, tenant)
    path = request.url.path.removeprefix("/v1")  # BASE_URL already ends in /v1

    if body.get("stream"):
        # Open the upstream stream and check status BEFORE returning 200, so an
        # upstream error surfaces as a real error response instead of a broken 200
        # stream.
        req = _upstream.build_request("POST", path, json=body)
        response = await _upstream.send(req, stream=True)
        if response.status_code >= 400:
            body_bytes = await response.aread()
            await response.aclose()
            return JSONResponse(
                status_code=response.status_code,
                content={"error": body_bytes.decode(errors="replace")},
            )

        async def stream_generator():
            try:
                async for chunk in response.aiter_bytes():
                    yield chunk
            finally:
                await response.aclose()

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",  # Prevents Nginx/reverse proxies from buffering chunks
            }
        )

    resp = await _upstream.post(path, json=body)
    return JSONResponse(status_code=resp.status_code, content=resp.json())

@app.get("/metrics")
async def metrics():
    """Expose the gateway's `_metrics` counters (per-tenant request counts, 429s) as JSON."""
    return JSONResponse(
        content={
            "metrics": dict(_metrics)  # Ensures standard dict serialization
        }
    )

@app.get("/healthz")
async def healthz():
    return {"ok": True, "backend": BACKEND}
