#!/usr/bin/env python3
"""Universal OpenAI-compatible effort, sampling & agent-harness proxy for YardCat-1-Flash (GLM-5.3-Flash).

Fixes every GLM-5.3-Flash local & AI-coding-harness serving quirk without retraining:
1. Preserves interleaved thinking across multi-turn tool loops: NEVER strips
   `reasoning_content` manually — delegates turn-boundary cleanup to GLM-5.3's
   native Jinja `clear_thinking=true` (`loop.index0 > ns.last_user_index`), so
   the model remembers its plan across tool calls instead of suffering amnesia.
2. Uses native `reasoning_effort` (`low` / `high` / `max`) with high safety-net
   `reasoning_budget_tokens` ceilings (`low: 1536`, `high: 3072`, `max: -1`)
   so complex harness prompts are never chopped mid-sentence while runaway loops
   are still prevented.
3. Applies verified GLM-5.3 sampling (`top_k=0` disabled, `top_p=0.95`,
   `min_p=0.01–0.02`, `repeat_penalty=1.0`, `temp=0.75/0.85/0.95`) and lifts
   brittle harness `temperature < 0.6` (e.g. `0.0`) to `0.70` to prevent greedy
   drift and instruction-following degradation.
4. Normalizes modern OpenAI harness payloads: merges leading `system`/`developer`
   messages cleanly (preventing raw mid-thread `<|system|>` tags), converts
   `max_completion_tokens` -> `max_tokens`, flattens text-only multipart arrays,
   normalizes `tool_calls` JSON arguments, adds CORS, full SSE streaming, and
   optional Bearer/`x-api-key` auth via `--api-key`.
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

BUDGET_MSG = "\nI have finished analyzing the requirements. Let me now provide the complete, accurate response.\n"

# Verified GLM-5.3-Flash / YardCat-1-Flash sampling presets:
# - top_k=0 (disabled) avoids triple-truncating GLM-5.3's 154K vocabulary
# - top_p=0.95 + min_p=0.01-0.02 + repeat_penalty=1.0 matches our 84.72% Frontier / 95% OOD (100% IFEval & JSON/tool) eval
# - high safety-net reasoning_budget_tokens ceilings prevent mid-thought chopping on complex coding prompts
SAMPLING_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "full": {
        "instant": {"temperature": 0.70, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "effort": "low",  "budget": 0},
        "low":     {"temperature": 0.75, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "effort": "low",  "budget": 1536},
        "high":    {"temperature": 0.85, "top_p": 0.95, "min_p": 0.02, "top_k": 0, "repeat_penalty": 1.0, "effort": "high", "budget": 3072},
        "max":     {"temperature": 0.95, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "effort": "max",  "budget": -1},
    },
    "balanced": {
        "instant": {"temperature": 0.70, "top_p": 0.95, "min_p": 0.02, "top_k": 0, "repeat_penalty": 1.0, "effort": "low",  "budget": 0},
        "low":     {"temperature": 0.75, "top_p": 0.95, "min_p": 0.02, "top_k": 0, "repeat_penalty": 1.0, "effort": "low",  "budget": 1536},
        "high":    {"temperature": 0.85, "top_p": 0.95, "min_p": 0.02, "top_k": 0, "repeat_penalty": 1.0, "effort": "high", "budget": 3072},
        "max":     {"temperature": 0.90, "top_p": 0.95, "min_p": 0.02, "top_k": 0, "repeat_penalty": 1.0, "effort": "max",  "budget": -1},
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


def _flatten_text_content(content: Any) -> Any:
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
            else:
                return content
        return "\n".join(parts)
    return content


def _normalize_messages(msgs: Any) -> Any:
    if not isinstance(msgs, list):
        return msgs

    normalized = []
    for m in msgs:
        if not isinstance(m, dict):
            normalized.append(m)
            continue
        m = dict(m)
        # IMPORTANT: Do NOT strip `reasoning_content` here!
        # GLM-5.3-Flash's Jinja template with `clear_thinking=true` automatically
        # clears stale thoughts before the last user turn while PRESERVING
        # interleaved thinking across tool-calling steps within the current task.
        if m.get("role") == "developer":
            m["role"] = "system"

        content = _flatten_text_content(m.get("content"))
        if content is None and "tool_calls" not in m:
            content = ""
        m["content"] = content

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
        normalized.append(m)

    # Merge leading system/developer messages into one clean system block, and
    # avoid emitting mid-conversation <|system|> tags that disrupt GLM-5.3 attention.
    leading_sys: list[str] = []
    idx = 0
    while idx < len(normalized) and isinstance(normalized[idx], dict) and normalized[idx].get("role") == "system":
        txt = str(normalized[idx].get("content") or "").strip()
        if txt:
            leading_sys.append(txt)
        idx += 1

    out: list[Any] = []
    if leading_sys:
        out.append({"role": "system", "content": "\n\n".join(leading_sys)})

    for m in normalized[idx:]:
        if isinstance(m, dict) and m.get("role") == "system":
            # Convert mid-thread developer/system nudges into clean user instructions
            txt = str(m.get("content") or "").strip()
            if txt:
                out.append({"role": "user", "content": f"[System Note]\n{txt}"})
        else:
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
    p["chat_template_kwargs"] = ctk

    if "reasoning_budget_tokens" not in p and "thinking_budget_tokens" not in p:
        if cfg["budget"] >= 0:
            p["reasoning_budget_tokens"] = cfg["budget"]
            if cfg["budget"] > 0:
                p.setdefault("reasoning_budget_message", BUDGET_MSG)

    for k in ("temperature", "top_p", "min_p", "top_k", "repeat_penalty"):
        p.setdefault(k, cfg[k])

    # Guard against brittle low temperatures (e.g. harness temperature=0.0) on GLM-5.3 reasoning
    try:
        if float(p.get("temperature", 0.75)) < 0.6:
            p["temperature"] = 0.70
    except (TypeError, ValueError):
        p["temperature"] = cfg["temperature"]

    # Guard against overly aggressive repeat_penalty (>1.05 causes syntax/instruction drift)
    try:
        if float(p.get("repeat_penalty", 1.0)) > 1.05:
            p["repeat_penalty"] = 1.0
    except (TypeError, ValueError):
        p["repeat_penalty"] = 1.0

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
            {"id": "yardcat-1-flash-low",     "object": "model", "created": now, "owned_by": "yardcat-ai"},
            {"id": "yardcat-1-flash-high",    "object": "model", "created": now, "owned_by": "yardcat-ai"},
            {"id": "yardcat-1-flash-max",     "object": "model", "created": now, "owned_by": "yardcat-ai"},
            {"id": "yardcat-1-flash",         "object": "model", "created": now, "owned_by": "yardcat-ai"},
            {"id": "yardcat-1-flash-instant", "object": "model", "created": now, "owned_by": "yardcat-ai"},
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
