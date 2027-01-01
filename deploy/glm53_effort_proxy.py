#!/usr/bin/env python3
"""Lightweight local OpenAI-compatible proxy for YardCat-1-Flash (GLM-5.3-Flash) on llama-server.

Automatically fixes GLM-5.3-Flash local serving quirks and applies optimal tier × effort presets:
1. Prevents silent fallback to `Reasoning Effort: Max` by always forwarding
   `reasoning_effort` (low | high | max) into `chat_template_kwargs`.
2. Forces `clear_thinking=true` on multi-turn agentic loops so stale <think>
   traces don't bloat 128K context or degrade KV/linear KDA state.
3. Injects tier-specific optimal sampling defaults (temperature, top_p, min_p,
   top_k, repeat_penalty=1.0) whenever the client omits them — configurable via
   `--tier full|balanced|pocket` (or `YARDCAT_TIER`).
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

UPSTREAM = os.environ.get("LLAMA_UPSTREAM_URL", "http://127.0.0.1:11436")
DEFAULT_EFFORT = os.environ.get("GLM53_DEFAULT_EFFORT", "low")
ACTIVE_TIER = os.environ.get("YARDCAT_TIER", "full").lower()

# Tier × Effort empirically verified sampling defaults (always keeps repeat_penalty=1.0)
SAMPLING_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "full": {
        "low":  {"temperature": 0.70, "top_p": 0.90, "min_p": 0.03, "top_k": 40, "repeat_penalty": 1.0},
        "high": {"temperature": 0.85, "top_p": 0.95, "min_p": 0.02, "top_k": 64, "repeat_penalty": 1.0},
        "max":  {"temperature": 0.95, "top_p": 0.95, "min_p": 0.02, "top_k": 0,  "repeat_penalty": 1.0},
    },
    "balanced": {
        "low":  {"temperature": 0.65, "top_p": 0.90, "min_p": 0.04, "top_k": 40, "repeat_penalty": 1.0},
        "high": {"temperature": 0.80, "top_p": 0.95, "min_p": 0.03, "top_k": 64, "repeat_penalty": 1.0},
        "max":  {"temperature": 0.90, "top_p": 0.95, "min_p": 0.03, "top_k": 0,  "repeat_penalty": 1.0},
    },
    "pocket": {
        "low":  {"temperature": 0.60, "top_p": 0.90, "min_p": 0.05, "top_k": 40, "repeat_penalty": 1.0},
        "high": {"temperature": 0.75, "top_p": 0.95, "min_p": 0.05, "top_k": 50, "repeat_penalty": 1.0},
        "max":  {"temperature": 0.85, "top_p": 0.95, "min_p": 0.04, "top_k": 64, "repeat_penalty": 1.0},
    },
}

app = FastAPI(title="YardCat-1-Flash Local Effort & Sampling Proxy")


def _infer_effort(payload: dict[str, Any]) -> str:
    explicit = payload.get("reasoning_effort")
    if isinstance(explicit, str) and explicit.lower() in ("low", "high", "max"):
        return explicit.lower()
    model_name = str(payload.get("model") or "").lower().strip()
    for suffix in ("low", "high", "max"):
        if model_name.endswith(f"-{suffix}") or model_name.endswith(f":{suffix}"):
            return suffix
    return DEFAULT_EFFORT


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy(path: str, request: Request) -> Response:
    url = f"{UPSTREAM.rstrip('/')}/{path.lstrip('/')}"
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}

    if request.method == "POST" and path.endswith("chat/completions") and body:
        try:
            payload: dict[str, Any] = await request.json()
            effort = _infer_effort(payload)
            payload["reasoning_effort"] = effort
            ctk = dict(payload.get("chat_template_kwargs") or {})
            ctk["reasoning_effort"] = effort
            ctk.setdefault("clear_thinking", True)
            payload["chat_template_kwargs"] = ctk

            tier_presets = SAMPLING_PRESETS.get(ACTIVE_TIER, SAMPLING_PRESETS["full"])
            for k, v in tier_presets[effort].items():
                payload.setdefault(k, v)

            async with httpx.AsyncClient(timeout=600.0) as client:
                r = await client.post(url, json=payload, headers=headers)
            return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))
        except Exception:
            pass

    async with httpx.AsyncClient(timeout=600.0) as client:
        r = await client.request(request.method, url, content=body, headers=headers, params=request.query_params)
    return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))


def main() -> None:
    global ACTIVE_TIER, DEFAULT_EFFORT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=11437)
    p.add_argument("--tier", choices=("full", "balanced", "pocket"), default=ACTIVE_TIER)
    p.add_argument("--default-effort", choices=("low", "high", "max"), default=DEFAULT_EFFORT)
    args = p.parse_args()
    ACTIVE_TIER = args.tier
    DEFAULT_EFFORT = args.default_effort
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
