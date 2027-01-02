#!/usr/bin/env python3
"""Universal OpenAI-compatible effort, sampling & agent-harness proxy for YardCat-1-Flash (GLM-5.3-Flash).

Implements all empirically verified GLM-5.3-Flash local & AI-coding-harness fixes:
1. Server-side bounded LRU `reasoning_content` cache + transparent re-injection:
   Standard OpenAI harnesses (Cursor, Cline, Codex, Aider, OpenCode) strip
   `reasoning_content` on Turn t+1, causing tool-loop amnesia and busting
   hybrid KDA/KV prefix caches. This proxy captures `reasoning_content` on both
   JSON and SSE streaming responses and transparently re-injects it on follow-up
   requests (dual-keyed by `tool_call_id` tuple and message content hash).
2. Deterministic zero-TTFT empty-content & leaked-`<tool_call>` recovery (JSON + SSE):
   Because GLM-5.3's Jinja template prefills `<|assistant|><think>` and YardCat's
   Anti-Overthinking RL rewards 0-token thinking on simple prompts, the model can
   rarely skip `</think>` and emit the answer inside `reasoning_content` with
   `content=""`. The proxy detects and recovers this cleanly without adding TTFT.
3. Mid-thread `developer`/`system` hygiene (preserves `ns.last_user_index`):
   Merges leading `system`/`developer` blocks cleanly, and folds mid-thread
   developer reminders into the preceding `tool` observation (or keeps `system`)
   instead of converting to `user`, which would wipe interleaved thinking.
4. Smart `clear_thinking` & template crash guards:
   Defaults `clear_thinking=False` (Z.AI Preserved Thinking) when `tools` are
   present, `True` for plain chat, always respects caller overrides, coerces
   `content: None -> ""` unconditionally (preventing `"None"` before `<tool_call>`),
   validates `tool_calls.function.arguments` as JSON objects, deduplicates
   `tool_call_id`s, and maps Anthropic `thinking.budget_tokens`.
5. Verified sweet-spot sampling (`top_k=0`, `top_p=0.95`, `min_p=0.01`,
   `repeat_penalty=1.0`, `temp=0.70/0.80/0.90`) with temperature floor guard
   (`temp < 0.60 -> 0.65` with tools / `0.70` chat) and generous safety-net
   `reasoning_budget_tokens` (`low: 1536/2048`, `high: 4096`, `max: -1`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

_DEPLOY_DIR = str(Path(__file__).resolve().parent)
if _DEPLOY_DIR not in sys.path:
    sys.path.insert(0, _DEPLOY_DIR)

try:
    from spatial_3d_critic import audit_3d_scene, build_repair_feedback_prompt
    from spatial_ttc_proxy_upgrade import (
        IntentDecision,
        _ANCHOR_GRAPH_PROTOCOL_HEADER,
        build_3d_spatial_scaffold,
        inject_proxy_3d_routing,
    )
    _HAS_3D_SUITE = True
except Exception:
    _HAS_3D_SUITE = False

UPSTREAM = os.environ.get("LLAMA_UPSTREAM_URL", "http://127.0.0.1:11436")
DEFAULT_MODE = os.environ.get("GLM53_DEFAULT_EFFORT", "low").lower()
ACTIVE_TIER = os.environ.get("YARDCAT_TIER", "full").lower()
API_KEY = os.environ.get("YARDCAT_API_KEY", "").strip()
AUTO_3D_ROUTING = os.environ.get("YARDCAT_AUTO_3D_ROUTING", "1").strip() != "0"
VERIFY_3D = os.environ.get("YARDCAT_VERIFY_3D", "0").strip() == "1"

BUDGET_MSG = "\nI have finished analyzing the requirements. Let me now provide the complete, accurate response.\n"

# Verified 5-agent sweet-spot sampling presets (empirically tested on A100):
SAMPLING_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "full": {
        "instant": {"temperature": 0.65, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "effort": "low",  "budget": 0,    "budget_tools": 0},
        "low":     {"temperature": 0.70, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "effort": "low",  "budget": 1536, "budget_tools": 2048},
        "high":    {"temperature": 0.80, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "effort": "high", "budget": 4096, "budget_tools": 4096},
        "max":     {"temperature": 0.90, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "effort": "max",  "budget": -1,   "budget_tools": -1},
    },
    "balanced": {
        "instant": {"temperature": 0.65, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "effort": "low",  "budget": 0,    "budget_tools": 0},
        "low":     {"temperature": 0.70, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "effort": "low",  "budget": 1536, "budget_tools": 2048},
        "high":    {"temperature": 0.80, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "effort": "high", "budget": 4096, "budget_tools": 4096},
        "max":     {"temperature": 0.90, "top_p": 0.95, "min_p": 0.01, "top_k": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "effort": "max",  "budget": -1,   "budget_tools": -1},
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

# Thread-safe bounded LRU cache for server-side `reasoning_content` preservation
MAX_RC_CACHE = 4096
_RC_LOCK = threading.Lock()
_RC_CACHE: OrderedDict[str, str] = OrderedDict()

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*([^<\s]+)(.*?)</tool_call>", re.S)
_ARG_PAIR_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)

app = FastAPI(title="YardCat-1-Flash Universal OpenAI-Compatible Proxy")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:24]


def _canonical_msg_sig(m: dict[str, Any] | None) -> str:
    if not isinstance(m, dict):
        return ""
    role = str(m.get("role") or "")
    content = str(m.get("content") or "").strip()
    tc_id = str(m.get("tool_call_id") or "")
    return f"{role}|{tc_id}|{content[:512]}"


def _canonical_tool_calls_sig(tool_calls: Any) -> str:
    if not isinstance(tool_calls, list) or not tool_calls:
        return ""
    parts = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        args = str(fn.get("arguments") or "")
        parts.append(f"{name}:{args}")
    return "|".join(parts)


def _rc_keys(prev_msg: dict[str, Any] | None, content: str, tool_calls: Any) -> list[str]:
    keys: list[str] = []
    prev_h = _sha(_canonical_msg_sig(prev_msg))
    if isinstance(tool_calls, list) and tool_calls:
        ids = tuple(str(tc.get("id") or "") for tc in tool_calls if isinstance(tc, dict) and tc.get("id"))
        if ids:
            keys.append("tc:" + _sha("|".join(ids)))
        tc_sig = _canonical_tool_calls_sig(tool_calls)
        if tc_sig:
            keys.append("tcsig:" + _sha(prev_h + "|" + tc_sig))
    c_clean = (content or "").strip()
    if c_clean:
        keys.append("txt:" + _sha(prev_h + "|" + c_clean))
    return keys


def _rc_put(keys: list[str], rc: str) -> None:
    rc_clean = (rc or "").strip()
    if not rc_clean or not keys:
        return
    with _RC_LOCK:
        for k in keys:
            _RC_CACHE[k] = rc_clean
            _RC_CACHE.move_to_end(k)
        while len(_RC_CACHE) > MAX_RC_CACHE:
            _RC_CACHE.popitem(last=False)


def _rc_get(keys: list[str]) -> str | None:
    if not keys:
        return None
    with _RC_LOCK:
        for k in keys:
            if k in _RC_CACHE:
                _RC_CACHE.move_to_end(k)
                return _RC_CACHE[k]
    return None


def _parse_leaked_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract leaked GLM-5.3 XML `<tool_call>` blocks into valid OpenAI tool_calls."""
    if "<tool_call>" not in text:
        return text, []
    found: list[dict[str, Any]] = []
    for m in _TOOL_CALL_RE.finditer(text):
        fn_name = m.group(1).strip()
        body = m.group(2)
        args_obj: dict[str, Any] = {}
        for km in _ARG_PAIR_RE.finditer(body):
            k = km.group(1).strip()
            raw_v = km.group(2).strip()
            try:
                args_obj[k] = json.loads(raw_v)
            except Exception:
                args_obj[k] = raw_v
        found.append({
            "id": f"call_{secrets.token_hex(8)}",
            "type": "function",
            "function": {"name": fn_name, "arguments": json.dumps(args_obj, ensure_ascii=False)},
        })
    cleaned = _TOOL_CALL_RE.sub("", text).strip()
    return cleaned, found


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


def _coerce_tool_args_json_object(raw_args: Any) -> str:
    """Guarantee `arguments` is a JSON object string so GLM-5.3's Jinja `_args.items()` never crashes."""
    if raw_args is None or raw_args == "":
        return "{}"
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, ensure_ascii=False)
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return "{}"
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return s
            return json.dumps({"input": parsed}, ensure_ascii=False)
        except Exception:
            return json.dumps({"raw": s}, ensure_ascii=False)
    return json.dumps({"input": raw_args}, ensure_ascii=False)


def _normalize_messages(msgs: Any) -> Any:
    if not isinstance(msgs, list):
        return msgs

    normalized: list[Any] = []
    seen_tc_ids: set[str] = set()
    id_remap: dict[str, str] = {}

    for m in msgs:
        if not isinstance(m, dict):
            normalized.append(m)
            continue
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"

        content = _flatten_text_content(m.get("content"))
        # Unconditionally coerce None -> "" (prevents live GGUF template rendering "None" before <tool_call>)
        if content is None:
            content = ""
        m["content"] = content

        if isinstance(m.get("tool_calls"), list):
            fixed_tc = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                tc = dict(tc)
                tc_id = str(tc.get("id") or "").strip()
                if not tc_id or tc_id in seen_tc_ids:
                    new_id = f"call_{secrets.token_hex(6)}"
                    if tc_id:
                        id_remap[tc_id] = new_id
                    tc_id = new_id
                seen_tc_ids.add(tc_id)
                tc["id"] = tc_id
                fn = tc.get("function")
                if isinstance(fn, dict):
                    fn = dict(fn)
                    fn["arguments"] = _coerce_tool_args_json_object(fn.get("arguments"))
                    tc["function"] = fn
                fixed_tc.append(tc)
            m["tool_calls"] = fixed_tc

        if m.get("role") == "tool" and m.get("tool_call_id"):
            old_id = str(m["tool_call_id"])
            if old_id in id_remap:
                m["tool_call_id"] = id_remap[old_id]

        normalized.append(m)

    # Merge leading system/developer messages into one clean system block.
    # For mid-thread developer/system reminders, DO NOT rewrite to `role: "user"`
    # (which shifts GLM-5.3's `ns.last_user_index` and wipes interleaved thinking!).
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
            txt = str(m.get("content") or "").strip()
            if not txt:
                continue
            # Fold into preceding tool observation if available, else preserve as `system`
            if out and isinstance(out[-1], dict) and out[-1].get("role") == "tool" and isinstance(out[-1].get("content"), str):
                out[-1] = dict(out[-1])
                out[-1]["content"] = (out[-1]["content"].rstrip() + f"\n\n[System Reminder]\n{txt}").strip()
            else:
                out.append(m)
        else:
            out.append(m)

    # Transparent server-side LRU re-injection of stripped `reasoning_content`
    for i, m in enumerate(out):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        rc = m.get("reasoning_content")
        c_str = m.get("content") if isinstance(m.get("content"), str) else ""
        if (not rc) and ("</think>" not in c_str):
            prev_m = out[i - 1] if i > 0 and isinstance(out[i - 1], dict) else None
            cached = _rc_get(_rc_keys(prev_m, c_str, m.get("tool_calls")))
            if cached:
                out[i] = dict(m)
                out[i]["reasoning_content"] = cached

    return out


def _normalize_chat_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    p = {k: v for k, v in payload.items() if k not in STRIP_KEYS and v is not None}
    if "max_completion_tokens" in p:
        mct = p.pop("max_completion_tokens")
        p.setdefault("max_tokens", mct)

    # Map Anthropic / Claude-Code-bridge `thinking` config if present
    anthropic_budget: int | None = None
    anthropic_disabled = False
    if isinstance(p.get("thinking"), dict):
        th = p.pop("thinking")
        t_type = str(th.get("type") or "").lower()
        if t_type == "disabled":
            anthropic_disabled = True
        elif t_type == "enabled" and isinstance(th.get("budget_tokens"), int):
            anthropic_budget = int(th["budget_tokens"])
    else:
        p.pop("thinking", None)

    if "messages" in p:
        p["messages"] = _normalize_messages(p["messages"])

    prev_msg: dict[str, Any] | None = None
    if isinstance(p.get("messages"), list) and p["messages"] and isinstance(p["messages"][-1], dict):
        prev_msg = p["messages"][-1]

    has_tools = bool(p.get("tools"))
    has_structured = bool(p.get("response_format"))

    model_name = str(p.get("model") or f"yardcat-1-flash-{DEFAULT_MODE}").lower().strip()
    is_3d_model = model_name.endswith("-3d") or model_name.endswith(":3d")
    raw_effort = str(p.get("reasoning_effort") or "").lower().strip()
    if not raw_effort and isinstance(p.get("reasoning"), dict):
        raw_effort = str(p["reasoning"].get("effort") or "").lower().strip()
    p.pop("reasoning", None)
    p.pop("reasoning_effort", None)

    if anthropic_disabled:
        mode = "instant"
    elif is_3d_model:
        mode = "high"
    elif raw_effort in EFFORT_MAP:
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

    # Respect caller chat_template_kwargs; default to Preserved Thinking (`clear_thinking=False`)
    # when tools are present so agentic coding retains constraints & KDA/KV prefix hits!
    ctk = dict(p.get("chat_template_kwargs") or {})
    ctk.setdefault("reasoning_effort", cfg["effort"])
    ctk.setdefault("clear_thinking", False if (has_tools or is_3d_model) else True)
    p["chat_template_kwargs"] = ctk

    if "reasoning_budget_tokens" not in p and "thinking_budget_tokens" not in p:
        budget = anthropic_budget if anthropic_budget is not None else (cfg["budget_tools"] if has_tools else cfg["budget"])
        if budget >= 0:
            p["reasoning_budget_tokens"] = budget
            if budget > 0:
                p.setdefault("reasoning_budget_message", BUDGET_MSG)

    for k in ("temperature", "top_p", "min_p", "top_k", "repeat_penalty", "presence_penalty"):
        p.setdefault(k, cfg[k])

    # Zero-retrain 3D/Spatial & Hard-Reasoning Auto-Routing + Parametric Anchor-Graph Scaffold
    intent_meta: dict[str, Any] = {"is_3d_model": is_3d_model, "category": "standard", "dialect": "none"}
    if _HAS_3D_SUITE and (AUTO_3D_ROUTING or is_3d_model) and mode != "instant":
        p, decision = inject_proxy_3d_routing(p)
        intent_meta["category"] = decision.category
        intent_meta["dialect"] = decision.dialect
        if is_3d_model and decision.category != "spatial_3d":
            intent_meta["category"] = "spatial_3d"
            intent_meta["dialect"] = "threejs"
            p["temperature"] = 0.68
            p.setdefault("top_n_sigma", 1.45)
            p.setdefault("dry_multiplier", 0.55)
            p.setdefault("dry_base", 1.75)
            p.setdefault("dry_allowed_length", 4)
            p.setdefault("dry_sequence_breakers", ["\n", ";", "{", "}"])
            msgs = list(p.get("messages") or [])
            already = any(
                isinstance(m, dict) and _ANCHOR_GRAPH_PROTOCOL_HEADER in str(m.get("content") or "")
                for m in msgs
            )
            if not already:
                scaffold = build_3d_spatial_scaffold("threejs")
                if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
                    m0 = dict(msgs[0])
                    m0["content"] = (str(m0.get("content") or "").rstrip() + "\n\n" + scaffold).strip()
                    msgs[0] = m0
                else:
                    msgs.insert(0, {"role": "system", "content": scaffold})
                p["messages"] = msgs

    # Temperature-invariant pre-softmax Top-n-sigma & code-safe DRY default for high/max reasoning
    if mode in ("high", "max"):
        p.setdefault("top_n_sigma", 1.50)
        p.setdefault("dry_multiplier", 0.50)
        p.setdefault("dry_base", 1.75)
        p.setdefault("dry_allowed_length", 4)
        p.setdefault("dry_sequence_breakers", ["\n", ";", "{", "}"])

    # Guard against brittle greedy temperatures (e.g., harness temperature=0.0) on GLM-5.3 reasoning
    try:
        if float(p.get("temperature", 0.70)) < 0.60:
            p["temperature"] = 0.65 if (has_tools or has_structured) else 0.70
    except (TypeError, ValueError):
        p["temperature"] = cfg["temperature"]

    # Guard against overly aggressive repeat_penalty (>1.05 causes syntax/instruction drift)
    try:
        if float(p.get("repeat_penalty", 1.0)) > 1.05:
            p["repeat_penalty"] = 1.0
    except (TypeError, ValueError):
        p["repeat_penalty"] = 1.0

    return p, prev_msg, intent_meta


def _recover_non_stream_json(data: dict[str, Any], prev_msg: dict[str, Any] | None) -> dict[str, Any]:
    """Recover empty-content `</think>`-skip responses and cache `reasoning_content` for Turn t+1."""
    choices = data.get("choices")
    if not isinstance(choices, list):
        return data
    for ch in choices:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue
        rc = (msg.get("reasoning_content") or "").strip()
        content = (msg.get("content") or "").strip()
        tcs = msg.get("tool_calls") or []

        # Case 1: Leaked XML `<tool_call>` inside content
        if not tcs and "<tool_call>" in content:
            cleaned, parsed_tcs = _parse_leaked_tool_calls(content)
            if parsed_tcs:
                msg["content"] = cleaned
                msg["tool_calls"] = parsed_tcs
                ch["finish_reason"] = "tool_calls"
                tcs = parsed_tcs
                content = cleaned

        # Case 2: Model skipped `</think>` and put the entire answer / tool call inside `reasoning_content`
        if ch.get("finish_reason") == "stop" and not content and not tcs and rc:
            cleaned, parsed_tcs = _parse_leaked_tool_calls(rc)
            if parsed_tcs:
                msg["tool_calls"] = parsed_tcs
                msg["content"] = ""
                msg["reasoning_content"] = cleaned or None
                ch["finish_reason"] = "tool_calls"
                tcs = parsed_tcs
                rc = cleaned
            else:
                msg["content"] = rc
                msg["reasoning_content"] = None
                content = rc
                rc = ""

        if rc:
            _rc_put(_rc_keys(prev_msg, content, tcs), rc)
    return data


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": "yardcat-1-flash",
        "rc_cache_size": len(_RC_CACHE),
        "auto_3d_routing": AUTO_3D_ROUTING and _HAS_3D_SUITE,
        "verify_3d": VERIFY_3D and _HAS_3D_SUITE,
    }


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
            {"id": "yardcat-1-flash-3d",      "object": "model", "created": now, "owned_by": "yardcat-ai"},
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

    is_chat = request.method == "POST" and path.rstrip("/").endswith("chat/completions") and bool(body)
    is_stream = False
    prev_msg: dict[str, Any] | None = None
    norm_payload: dict[str, Any] | None = None
    intent_meta: dict[str, Any] = {"is_3d_model": False, "category": "standard", "dialect": "none"}

    if is_chat:
        try:
            payload = json.loads(body)
            is_stream = bool(payload.get("stream"))
            norm_payload, prev_msg, intent_meta = _normalize_chat_payload(payload)
            body = json.dumps(norm_payload).encode("utf-8")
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

    # Non-streaming chat completion: apply empty-content/tool recovery, optional 3D critic repair & LRU cache
    if is_chat and not is_stream:
        raw_bytes = await resp.aread()
        status_code = resp.status_code
        media_type = resp.headers.get("content-type")
        await resp.aclose()
        try:
            data = json.loads(raw_bytes)
            data = _recover_non_stream_json(data, prev_msg)

            should_verify_3d = (
                _HAS_3D_SUITE
                and norm_payload is not None
                and (VERIFY_3D or intent_meta.get("is_3d_model"))
                and intent_meta.get("category") == "spatial_3d"
                and intent_meta.get("dialect") not in ("none", "glsl_sdf")
            )
            if should_verify_3d:
                msg1 = ((data.get("choices") or [{}])[0].get("message") or {})
                code1 = str(msg1.get("content") or "")
                rc1 = str(msg1.get("reasoning_content") or "")
                dialect_hint = intent_meta.get("dialect")
                rep1 = audit_3d_scene(code1, dialect=dialect_hint)
                best_data = data
                best_rep = rep1
                repairs_done = 0

                if (not rep1.passed) and rep1.dialect != "unknown":
                    repairs_done = 1
                    repair_msgs = list(norm_payload.get("messages") or [])
                    asst_turn: dict[str, Any] = {"role": "assistant", "content": code1}
                    if rc1:
                        asst_turn["reasoning_content"] = rc1
                    repair_msgs.append(asst_turn)
                    repair_msgs.append({"role": "user", "content": build_repair_feedback_prompt(rep1)})

                    rep_payload = dict(norm_payload)
                    rep_payload["messages"] = repair_msgs
                    rep_payload["temperature"] = 0.65
                    ctk_rep = dict(rep_payload.get("chat_template_kwargs") or {})
                    ctk_rep["clear_thinking"] = False
                    ctk_rep["reasoning_effort"] = "high"
                    rep_payload["chat_template_kwargs"] = ctk_rep

                    rep_resp = await client.post(
                        url,
                        content=json.dumps(rep_payload).encode("utf-8"),
                        headers=headers,
                        params=request.query_params,
                    )
                    if rep_resp.status_code < 400:
                        data2 = _recover_non_stream_json(rep_resp.json(), repair_msgs[-1])
                        msg2 = ((data2.get("choices") or [{}])[0].get("message") or {})
                        rep2 = audit_3d_scene(str(msg2.get("content") or ""), dialect=rep1.dialect)
                        if rep2.score >= best_rep.score:
                            best_data = data2
                            best_rep = rep2

                best_data = dict(best_data)
                best_data["x_yardcat_3d_verification"] = {
                    "dialect": best_rep.dialect,
                    "up_axis": best_rep.up_axis,
                    "initial_score": rep1.score,
                    "final_score": best_rep.score,
                    "passed": best_rep.passed,
                    "part_count": best_rep.part_count,
                    "connected_components": best_rep.connected_components,
                    "repairs_attempted": repairs_done,
                    "remaining_issues": [
                        {"severity": i.severity, "code": i.code, "message": i.message}
                        for i in best_rep.issues
                    ],
                }
                data = best_data

            await client.aclose()
            return JSONResponse(status_code=status_code, content=data)
        except Exception:
            await client.aclose()
            return StreamingResponse(iter([raw_bytes]), status_code=status_code, media_type=media_type)

    out_h = {
        k: v
        for k, v in resp.headers.items()
        if k.lower() not in ("content-encoding", "transfer-encoding", "connection", "content-length")
    }

    # Streaming SSE chat completion: zero-TTFT passthrough + LRU rc capture + terminal empty-content recovery!
    if is_chat and is_stream:
        async def sse_gen():
            rc_parts: list[str] = []
            content_parts: list[str] = []
            tc_accum: dict[int, dict[str, Any]] = {}
            emitted_content = False
            emitted_tools = False
            buf = ""
            try:
                async for chunk in resp.aiter_bytes():
                    buf += chunk.decode("utf-8", "replace")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        stripped = line.strip()
                        if stripped.startswith("data: ") and stripped != "data: [DONE]":
                            try:
                                obj = json.loads(stripped[6:])
                                choices = obj.get("choices") or []
                                recovered_chunk = None
                                for ch in choices:
                                    delta = ch.get("delta") or {}
                                    if delta.get("reasoning_content"):
                                        rc_parts.append(str(delta["reasoning_content"]))
                                    if delta.get("content"):
                                        emitted_content = True
                                        content_parts.append(str(delta["content"]))
                                    for tc in (delta.get("tool_calls") or []):
                                        emitted_tools = True
                                        idx = int(tc.get("index", 0))
                                        slot = tc_accum.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                                        if tc.get("id"):
                                            slot["id"] = str(tc["id"])
                                        fn = tc.get("function") or {}
                                        if fn.get("name"):
                                            slot["function"]["name"] += str(fn["name"])
                                        if fn.get("arguments"):
                                            slot["function"]["arguments"] += str(fn["arguments"])
                                    # Zero-TTFT empty-content recovery right before terminal stop chunk!
                                    if ch.get("finish_reason") == "stop" and not emitted_content and not emitted_tools and rc_parts:
                                        full_rc = "".join(rc_parts).strip()
                                        if full_rc:
                                            cleaned, parsed_tcs = _parse_leaked_tool_calls(full_rc)
                                            if parsed_tcs:
                                                indexed_tcs = [{"index": i, **t} for i, t in enumerate(parsed_tcs)]
                                                recovered_chunk = {
                                                    "id": obj.get("id"), "object": "chat.completion.chunk",
                                                    "created": obj.get("created"), "model": obj.get("model"),
                                                    "choices": [{"index": ch.get("index", 0), "delta": {"tool_calls": indexed_tcs}, "finish_reason": None}],
                                                }
                                                ch["finish_reason"] = "tool_calls"
                                                for i, t in enumerate(parsed_tcs):
                                                    tc_accum[i] = t
                                                emitted_tools = True
                                            else:
                                                recovered_chunk = {
                                                    "id": obj.get("id"), "object": "chat.completion.chunk",
                                                    "created": obj.get("created"), "model": obj.get("model"),
                                                    "choices": [{"index": ch.get("index", 0), "delta": {"content": full_rc}, "finish_reason": None}],
                                                }
                                                content_parts.append(full_rc)
                                                emitted_content = True
                                                rc_parts.clear()
                                if recovered_chunk is not None:
                                    yield f"data: {json.dumps(recovered_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                                    yield f"data: {json.dumps(obj, ensure_ascii=False)}\n".encode("utf-8")
                                    continue
                            except Exception:
                                pass
                        yield (line + "\n").encode("utf-8")
                if buf:
                    yield buf.encode("utf-8")
            finally:
                full_rc = "".join(rc_parts).strip()
                if full_rc:
                    final_tcs = [tc_accum[i] for i in sorted(tc_accum)] if tc_accum else None
                    _rc_put(_rc_keys(prev_msg, "".join(content_parts), final_tcs), full_rc)
                await resp.aclose()
                await client.aclose()

        return StreamingResponse(sse_gen(), status_code=resp.status_code, headers=out_h, media_type=resp.headers.get("content-type"))

    async def gen():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(gen(), status_code=resp.status_code, headers=out_h, media_type=resp.headers.get("content-type"))


def main() -> None:
    global UPSTREAM, ACTIVE_TIER, DEFAULT_MODE, API_KEY, AUTO_3D_ROUTING, VERIFY_3D
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", default=UPSTREAM, help="llama-server base URL (default: http://127.0.0.1:11436)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=11437)
    p.add_argument("--tier", choices=("full", "balanced"), default=ACTIVE_TIER)
    p.add_argument("--default-effort", choices=("instant", "low", "high", "max"), default=DEFAULT_MODE)
    p.add_argument("--api-key", default=API_KEY, help="Optional Bearer / x-api-key required for remote access")
    p.add_argument("--verify-3d", action="store_true", default=VERIFY_3D, help="Enable 5-dialect 3D geometry critic + 1-turn self-repair on non-streaming 3D prompts")
    p.add_argument("--no-auto-3d-routing", action="store_true", help="Disable automatic 3D/spatial prompt routing & Anchor-Graph scaffold")
    args = p.parse_args()
    UPSTREAM = args.upstream
    ACTIVE_TIER = args.tier
    DEFAULT_MODE = args.default_effort
    API_KEY = args.api_key.strip()
    VERIFY_3D = bool(args.verify_3d)
    AUTO_3D_ROUTING = not bool(args.no_auto_3d_routing)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
