#!/usr/bin/env python3
"""Universal OpenAI-compatible effort, sampling & thinking-budget proxy for YardCat-1-Flash (GLM-5.3-Flash).

Solves every local & AI-coding-harness serving quirk out of the box:
1. Prevents silent fallback to `Reasoning Effort: Max` by mapping model IDs
   (`yardcat-1-flash-instant`, `yardcat-1-flash-low`, `yardcat-1-flash-high`,
   `yardcat-1-flash-max`) and `reasoning_effort` into `chat_template_kwargs`.
2. Enforces `llama.cpp`'s native sampler-level `reasoning_budget_tokens` hard cap
   per mode (`instant: 0`, `low: 384`, `high: 1024`, `max: 3072`) with a smooth
   `reasoning_budget_message` transition into the visible final answer so the
   model never gets stuck drafting whole files inside `<think>`.
3. Strips stale `reasoning_content` from multi-turn history and sets
   `clear_thinking=true` so long agentic sessions stay crisp and fast.
4. Normalizes modern OpenAI harness payloads (CORS, `max_completion_tokens`,
   `role: "developer"`, multipart text content arrays, `tool_calls` JSON args,
   full SSE streaming, and optional Bearer/`x-api-key` auth via `--api-key`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

UPSTREAM = os.environ.get("LLAMA_UPSTREAM_URL", "http://127.0.0.1:11436")
DEFAULT_MODE = os.environ.get("GLM53_DEFAULT_EFFORT", "low").lower()
ACTIVE_TIER = os.environ.get("YARDCAT_TIER", "full").lower()
API_KEY = os.environ.get("YARDCAT_API_KEY", "").strip()

BUDGET_MSG = "\nI have the key points ready. Let me write the final response clearly now.\n"

# Verified Tier x Mode sampling presets + native llama.cpp hard reasoning_budget_tokens caps
SAMPLING_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "full": {
        "instant": {"temperature": 0.65, "top_p": 0.90, "min_p": 0.03, "top_k": 40, "repeat_penalty": 1.0, "effort": "low",  "budget": 0},
        "low":     {"temperature": 0.70, "top_p": 0.90, "min_p": 0.03, "top_k": 40, "repeat_penalty": 1.0, "effort": "low",  "budget": 384},
        "high":    {"temperature": 0.85, "top_p": 0.95, "min_p": 0.02, "top_k": 64, "repeat_penalty": 1.0, "effort": "high", "budget": 1024},
        "max":     {"temperature": 0.95, "top_p": 0.95, "min_p": 0.02, "top_k": 0,  "repeat_penalty": 1.0, "effort": "max",  "budget": 3072},
    },
    "balanced": {
        "instant": {"temperature": 0.60, "top_p": 0.90, "min_p": 0.04, "top_k": 40, "repeat_penalty": 1.0, "effort": "low",  "budget": 0},
        "low":     {"temperature": 0.65, "top_p": 0.90, "min_p": 0.04, "top_k": 40, "repeat_penalty": 1.0, "effort": "low",  "budget": 384},
        "high":    {"temperature": 0.80, "top_p": 0.95, "min_p": 0.03, "top_k": 64, "repeat_penalty": 1.0, "effort": "high", "budget": 1024},
        "max":     {"temperature": 0.90, "top_p": 0.95, "min_p": 0.03, "top_k": 0,  "repeat_penalty": 1.0, "effort": "max",  "budget": 3072},
    },
}

STRIP_KEYS = {
    "store", "service_tier", "metadata", "prompt_cache_key",
    "safety_identifier", "prediction", "audio", "modalities", "web_search_options",
}
EFFORT_MAP = {
    "none": "instant", "off": "instant", "instant": "instant",
    "minimal": "low", "low": "low",
    "medium": "high", "high": "high",
    "xhigh": "max", "max": "max",
}

app = FastAPI(title="YardCat-1-Flash Universal OpenAI-Compatible Proxy")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _is_authorized(req: Request) -> bool:
    if not API_KEY:
        return True
    auth = (req.headers.get("authorization") or "").strip()
    if auth == f"Bearer {API_KEY}" or auth == API_KEY:
        return True
    for h in ("x-api-key", "api-key"):
        if (req.headers.get(h) or "").strip() == API_KEY:
            return True
    return False


def _openai_error(status: int, message: str, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": err_type, "param": None, "code": str(status)}},
    )


def _normalize_messages(msgs: Any) -> Any:
    if not isinstance(msgs, list):
        return msgs
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            out.append(m)
            continue
        m = dict(m)
        m.pop("reasoning_content", None)
        if m.get("role") == "developer":
            m["role"] = "system"
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            all_text = True
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
                    parts.append(str(part.get("text") or ""))
                elif isinstance(part, str):
                    parts.append(part)
                else:
                    all_text = False
                    break
            if all_text:
                m["content"] = "\n".join(parts)
        elif content is None and "tool_calls" not in m:
            m["content"] = ""
        if isinstance(m.get("tool_calls"), list):
            fixed_tc = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = tc.get("function")
                if isinstance(fn, dict) and not isinstance(fn.get("arguments"), str):
                    fn = dict(fn)
                    fn["arguments"] = json.dumps(fn.get("arguments") or {})
                    tc["function"] = fn
                fixed_tc.append(tc)
            m["tool_calls"] = fixed_tc
        out.append(m)
    return out


def _normalize_chat_payload(payload: dict[str, Any]) -> dict[str, Any]:
    p = {k: v for k, v in payload.items() if k not in STRIP_KEYS and v is not None}
    if "max_completion_tokens" in p:
        mct = p.pop("max_completion_tokens")
        p.setdefault("max_tokens", mct)
    if "messages" in p:
        p["messages"] = _normalize_messages(p["messages"])

    model_name = str(p.get("model") or f"yardcat-1-flash-{DEFAULT_MODE}").lower().strip()
    raw_effort = str(p.get("reasoning_effort") or "").lower().strip()
    if not raw_effort and isinstance(p.get("reasoning"), dict):
        raw_effort = str(p["reasoning"].get("effort") or "").lower().strip()
    p.pop("reasoning", None)
    p.pop("reasoning_effort", None)

    if raw_effort in EFFORT_MAP:
        mode = EFFORT_MAP[raw_effort]
    elif model_name.endswith("-instant") or model_name.endswith("-nothink"):
        mode = "instant"
    elif model_name.endswith("-high") or model_name.endswith(":high"):
        mode = "high"
    elif model_name.endswith("-max") or model_name.endswith(":max"):
        mode = "max"
    elif model_name.endswith("-low") or model_name.endswith(":low"):
        mode = "low"
    else:
        mode = DEFAULT_MODE if DEFAULT_MODE in ("instant", "low", "high", "max") else "low"

    tier_presets = SAMPLING_PRESETS.get(ACTIVE_TIER, SAMPLING_PRESETS["full"])
    cfg = tier_presets[mode]

    ctk = dict(p.get("chat_template_kwargs") or {})
    ctk["reasoning_effort"] = cfg["effort"]
    ctk["clear_thinking"] = True
    if mode == "instant":
        ctk["enable_thinking"] = False
    p["chat_template_kwargs"] = ctk

    if "reasoning_budget_tokens" not in p and "thinking_budget_tokens" not in p:
        p["reasoning_budget_tokens"] = cfg["budget"]
        if cfg["budget"] > 0:
            p.setdefault("reasoning_budget_message", BUDGET_MSG)

    for k in ("temperature", "top_p", "min_p", "top_k", "repeat_penalty"):
        p.setdefault(k, cfg[k])
    if p.get("temperature") == 0 or p.get("temperature") == 0.0:
        p["temperature"] = 0.2
    return p


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": "yardcat-1-flash"}


@app.get("/v1/models")
async def list_models(request: Request) -> JSONResponse:
    if not _is_authorized(request):
        return _openai_error(401, "Invalid or missing API key", "authentication_error")
    now = int(time.time())
    return JSONResponse({
        "object": "list",
        "data": [
            {"id": "yardcat-1-flash-instant", "object": "model", "created": now, "owned_by": "yardcat-ai"},
            {"id": "yardcat-1-flash-low",     "object": "model", "created": now, "owned_by": "yardcat-ai"},
            {"id": "yardcat-1-flash-high",    "object": "model", "created": now, "owned_by": "yardcat-ai"},
            {"id": "yardcat-1-flash-max",     "object": "model", "created": now, "owned_by": "yardcat-ai"},
            {"id": "yardcat-1-flash",         "object": "model", "created": now, "owned_by": "yardcat-ai"},
        ],
    })


@app.get("/v1/models/{model_id:path}")
async def get_model(model_id: str, request: Request) -> JSONResponse:
    if not _is_authorized(request):
        return _openai_error(401, "Invalid or missing API key", "authentication_error")
    return JSONResponse({"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "yardcat-ai"})


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy(path: str, request: Request):
    if request.method == "OPTIONS":
        return JSONResponse({"ok": True})
    if not _is_authorized(request):
        return _openai_error(401, "Invalid or missing API key", "authentication_error")

    url = f"{UPSTREAM.rstrip('/')}/{path.lstrip('/')}"
    body = await request.body()
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "authorization", "x-api-key", "api-key", "accept-encoding")
    }
    if request.method == "POST" and path.rstrip("/").endswith("chat/completions") and body:
        try:
            payload = json.loads(body)
            payload = _normalize_chat_payload(payload)
            body = json.dumps(payload).encode("utf-8")
            headers["content-type"] = "application/json"
        except Exception as e:
            return _openai_error(400, f"Malformed JSON payload: {e}")

    try:
        client = httpx.AsyncClient(timeout=None)
        req = client.build_request(request.method, url, content=body, headers=headers, params=request.query_params)
        resp = await client.send(req, stream=True)
    except Exception as e:
        traceback.print_exc()
        return _openai_error(503, f"Upstream llama-server unavailable: {e}", "server_error")

    if resp.status_code >= 400:
        err_body = await resp.aread()
        await resp.aclose()
        await client.aclose()
        try:
            parsed = json.loads(err_body)
            if "error" in parsed:
                return JSONResponse(status_code=resp.status_code, content=parsed)
        except Exception:
            pass
        return _openai_error(resp.status_code, err_body.decode("utf-8", "replace")[:500], "server_error")

    async def gen():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()

    out_h = {
        k: v
        for k, v in resp.headers.items()
        if k.lower() not in ("content-encoding", "transfer-encoding", "connection", "content-length")
    }
    return StreamingResponse(gen(), status_code=resp.status_code, headers=out_h, media_type=resp.headers.get("content-type"))


def main() -> None:
    global UPSTREAM, ACTIVE_TIER, DEFAULT_MODE, API_KEY
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", default=UPSTREAM, help="llama-server base URL (default: http://127.0.0.1:11436)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=11437)
    p.add_argument("--tier", choices=("full", "balanced"), default=ACTIVE_TIER)
    p.add_argument("--default-effort", choices=("instant", "low", "high", "max"), default=DEFAULT_MODE)
    p.add_argument("--api-key", default=API_KEY, help="Optional Bearer / x-api-key required for remote access")
    args = p.parse_args()
    UPSTREAM = args.upstream
    ACTIVE_TIER = args.tier
    DEFAULT_MODE = args.default_effort
    API_KEY = args.api_key.strip()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
