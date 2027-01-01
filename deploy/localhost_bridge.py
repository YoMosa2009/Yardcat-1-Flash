#!/usr/bin/env python3
"""Localhost forwarder for YardCat-1-Flash running on Google Colab (or any remote server).

Exposes your remote Colab HTTPS endpoint (e.g. https://xxxx.trycloudflare.com)
locally at http://127.0.0.1:11437/v1 with full SSE streaming support, so any
AI coding harness that expects a localhost OpenAI-compatible URL works seamlessly.

Usage:
    python deploy/localhost_bridge.py --upstream https://xxxx.trycloudflare.com
"""

from __future__ import annotations

import argparse
import os

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

UPSTREAM = os.environ.get("YARDCAT_REMOTE_URL", "")
DEFAULT_API_KEY = os.environ.get("YARDCAT_API_KEY", "")

app = FastAPI(title="YardCat-1-Flash Localhost Bridge")


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def forward(path: str, request: Request):
    url = f"{UPSTREAM.rstrip('/')}/{path.lstrip('/')}"
    body = await request.body()
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "connection")
    }
    if DEFAULT_API_KEY and "authorization" not in {k.lower() for k in headers}:
        headers["Authorization"] = f"Bearer {DEFAULT_API_KEY}"

    client = httpx.AsyncClient(timeout=None)
    req = client.build_request(
        request.method, url, content=body, headers=headers, params=request.query_params
    )
    resp = await client.send(req, stream=True)

    async def stream_body():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()

    out_headers = {
        k: v
        for k, v in resp.headers.items()
        if k.lower() not in ("content-encoding", "transfer-encoding", "connection", "content-length")
    }
    return StreamingResponse(
        stream_body(),
        status_code=resp.status_code,
        headers=out_headers,
        media_type=resp.headers.get("content-type"),
    )


def main() -> None:
    global UPSTREAM, DEFAULT_API_KEY
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True, help="Colab tunnel base URL, e.g. https://xxxx.trycloudflare.com")
    p.add_argument("--api-key", default="", help="Optional default Bearer API key to inject if client omits it")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=11437)
    args = p.parse_args()
    UPSTREAM = args.upstream
    DEFAULT_API_KEY = args.api_key
    print(f"[YardCat Localhost Bridge] http://{args.host}:{args.port}/v1  --->  {UPSTREAM.rstrip('/')}/v1")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
