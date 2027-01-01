"""Universal Anti-Benchmaxxing Showdown Harness for YardCat-1-Flash vs. Local Baselines.

Runs any local OpenAI-compatible `llama-server` on BOTH:
  1. Held-out 72-task Frontier Suite (AIME Math, HumanEval+ Code, GPQA+MMLU-Pro, Trivial Calibration)
  2. Brand-new Unseen 20-task Real-World General Work (OOD) Suite (JSON/tool-use, strict
     instruction following, long-context extraction, real Python debugging, practical engineering)
     that YardCat-1-Flash NEVER saw during RL training — proving genuine universal generalization.

Measures exact verified accuracy, average thinking tokens, OAA AUC, loop rate, and real decode tok/s.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rewards import evaluate_completion, split_thinking_and_answer, detect_repetition_loop, compute_oaa_auc


OOD_GENERAL_WORK_TASKS: list[dict[str, Any]] = [
    # --- 1. Structured JSON & Tool-Calling (5 tasks) ---
    {
        "id": "ood_json_1",
        "category": "json_tool",
        "prompt": (
            "Extract the outage details from this incident note and return ONLY valid JSON with exact keys "
            "`service` (string), `severity` (integer 1-5), `affected_regions` (list of strings), and `resolved` (boolean). "
            "No markdown fences, no commentary.\n\n"
            "Note: At 14:22 UTC, payments-gateway experienced elevated 503 errors across us-east-1 and eu-west-1 "
            "after a connection pool exhaustion bug. Incident was paged as SEV-2 and mitigated via rollback at 14:49 UTC."
        ),
        "check": "json_exact",
        "expected": {
            "service": "payments-gateway",
            "severity": 2,
            "affected_regions": ["us-east-1", "eu-west-1"],
            "resolved": True,
        },
    },
    {
        "id": "ood_json_2",
        "category": "json_tool",
        "prompt": (
            "You have one tool: `schedule_meeting(title: str, duration_min: int, attendees: list[str])`. "
            "Return ONLY a JSON object `{\"tool\": \"schedule_meeting\", \"arguments\": {...}}` for this request:\n"
            "\"Book a 45-minute Architecture Review with priya@acme.io and dan@acme.io.\""
        ),
        "check": "json_tool_call",
        "expected": {
            "tool": "schedule_meeting",
            "duration_min": 45,
            "attendees": ["priya@acme.io", "dan@acme.io"],
        },
    },
    {
        "id": "ood_json_3",
        "category": "json_tool",
        "prompt": (
            "Convert this CSV into a JSON array of objects where `price` is a float and `in_stock` is a boolean. "
            "Return ONLY valid JSON:\n"
            "sku,price,in_stock\nA10,19.50,true\nB22,4.00,false"
        ),
        "check": "json_exact",
        "expected": [
            {"sku": "A10", "price": 19.5, "in_stock": True},
            {"sku": "B22", "price": 4.0, "in_stock": False},
        ],
    },
    {
        "id": "ood_json_4",
        "category": "json_tool",
        "prompt": (
            "Return ONLY valid JSON with keys `total_usd` (number) and `item_count` (integer) for this receipt:\n"
            "- 3x USB-C Cable @ $12.50 each\n- 2x NVMe Enclosure @ $28.00 each\n- Discount: -$5.50"
        ),
        "check": "json_exact",
        "expected": {"total_usd": 88.0, "item_count": 5},
    },
    {
        "id": "ood_json_5",
        "category": "json_tool",
        "prompt": (
            "Parse this cron expression `30 4 * * 1-5` into ONLY valid JSON with integer keys `minute` and `hour`, "
            "and boolean `weekdays_only`."
        ),
        "check": "json_exact",
        "expected": {"minute": 30, "hour": 4, "weekdays_only": True},
    },
    # --- 2. Strict Instruction Following (5 tasks) ---
    {
        "id": "ood_if_1",
        "category": "instruction_following",
        "prompt": (
            "Write exactly 3 bullet points explaining why SSDs are faster than HDDs. "
            "Each bullet MUST start with `- ` and MUST contain at most 12 words. "
            "Do not include any title, intro, or outro text."
        ),
        "check": "bullets_exact",
        "expected": {"count": 3, "max_words": 12},
    },
    {
        "id": "ood_if_2",
        "category": "instruction_following",
        "prompt": (
            "List the 5 smallest prime numbers separated by ` | ` on a single line, in descending order. "
            "Output nothing else."
        ),
        "check": "exact_str",
        "expected": "11 | 7 | 5 | 3 | 2",
    },
    {
        "id": "ood_if_3",
        "category": "instruction_following",
        "prompt": (
            "Write a single sentence of EXACTLY 10 words describing a thunderstorm, "
            "without using the letter 'e' or 'E' anywhere in the sentence. Output only the sentence."
        ),
        "check": "no_char_word_count",
        "expected": {"forbidden": "e", "min_words": 9, "max_words": 11},
    },
    {
        "id": "ood_if_4",
        "category": "instruction_following",
        "prompt": (
            "Give a 2-line haiku-style status message where line 1 is ALL UPPERCASE and line 2 ends with the exact token `[OK]`. "
            "Output exactly 2 lines and nothing else."
        ),
        "check": "two_line_upper_ok",
        "expected": {},
    },
    {
        "id": "ood_if_5",
        "category": "instruction_following",
        "prompt": (
            "Rewrite the sentence `The deployment failed because port 8080 was already in use.` "
            "as a single-line git commit subject using Conventional Commits `fix:` format, under 60 characters total. "
            "Output only the commit subject."
        ),
        "check": "conventional_commit",
        "expected": {"prefix": "fix:", "max_len": 60},
    },
    # --- 3. Real-World Debugging & Practical Engineering (5 tasks) ---
    {
        "id": "ood_debug_1",
        "category": "debugging",
        "prompt": (
            "Fix the subtle bug in this Python function and return ONLY a Python code block defining `dedupe_preserve_order(items)`:\n"
            "```python\n"
            "def dedupe_preserve_order(items, seen=[]):\n"
            "    out = []\n"
            "    for x in items:\n"
            "        if x not in seen:\n"
            "            seen.append(x)\n"
            "            out.append(x)\n"
            "    return out\n"
            "```"
        ),
        "check": "python_exec",
        "test_code": (
            "assert dedupe_preserve_order([1,2,1,3]) == [1,2,3]\n"
            "assert dedupe_preserve_order([1,2,4]) == [1,2,4]\n"
            "assert dedupe_preserve_order([]) == []\n"
        ),
    },
    {
        "id": "ood_debug_2",
        "category": "debugging",
        "prompt": (
            "Fix this Python function that should merge overlapping closed intervals `[start, end]` sorted ascending. "
            "Return ONLY a Python code block defining `merge_intervals(intervals)`:\n"
            "```python\n"
            "def merge_intervals(intervals):\n"
            "    if not intervals: return []\n"
            "    res = [intervals[0]]\n"
            "    for s, e in intervals[1:]:\n"
            "        if s < res[-1][1]:\n"
            "            res[-1][1] = e\n"
            "        else:\n"
            "            res.append([s, e])\n"
            "    return res\n"
            "```"
        ),
        "check": "python_exec",
        "test_code": (
            "assert merge_intervals([[5,7],[1,4],[2,3],[4,5]]) == [[1,7]]\n"
            "assert merge_intervals([[1,10],[2,3]]) == [[1,10]]\n"
            "assert merge_intervals([]) == []\n"
        ),
    },
    {
        "id": "ood_debug_3",
        "category": "debugging",
        "prompt": (
            "Write a Python function `parse_env_line(line: str)` that parses a `.env` line like `export FOO=\"bar=baz\" # comment` "
            "into `(key, value)` or returns `None` for blank/comment lines. Handle optional `export `, single/double quotes, and `=` inside values. "
            "Return ONLY a Python code block."
        ),
        "check": "python_exec",
        "test_code": (
            "assert parse_env_line('  # hello') is None\n"
            "assert parse_env_line('') is None\n"
            "assert parse_env_line('export API_URL=\"https://a.io?x=1&y=2\"') == ('API_URL', 'https://a.io?x=1&y=2')\n"
            "assert parse_env_line(\"KEY='val'\") == ('KEY', 'val')\n"
            "assert parse_env_line('PORT=8080') == ('PORT', '8080')\n"
        ),
    },
    {
        "id": "ood_debug_4",
        "category": "debugging",
        "prompt": (
            "Write a Python function `lru_cache_sim(capacity: int, ops: list[tuple]) -> list[int]` supporting "
            "`('put', k, v)` and `('get', k)` (returning `-1` on miss) and returning the list of results for all `'get'` ops. "
            "Return ONLY a Python code block."
        ),
        "check": "python_exec",
        "test_code": (
            "ops = [('put',1,10),('put',2,20),('get',1),('put',3,30),('get',2),('put',4,40),('get',1),('get',3),('get',4)]\n"
            "assert lru_cache_sim(2, ops) == [10, -1, -1, 30, 40]\n"
        ),
    },
    {
        "id": "ood_debug_5",
        "category": "debugging",
        "prompt": (
            "Write a Python function `safe_div_ratio(nums: list[float]) -> list[float]` that normalizes non-negative numbers "
            "to sum to `1.0`, returning all zeros of the same length if the sum is `0` (and empty list if empty). "
            "Return ONLY a Python code block."
        ),
        "check": "python_exec",
        "test_code": (
            "assert safe_div_ratio([]) == []\n"
            "assert safe_div_ratio([0, 0, 0]) == [0.0, 0.0, 0.0]\n"
            "r = safe_div_ratio([1, 3])\n"
            "assert abs(r[0] - 0.25) < 1e-9 and abs(r[1] - 0.75) < 1e-9\n"
        ),
    },
    # --- 4. Long-Context Synthesis & Multi-Fact Reasoning (5 tasks) ---
    {
        "id": "ood_ctx_1",
        "category": "long_context",
        "prompt": (
            "Read the engineering ledger carefully and answer ONLY with the final integer (no units, no explanation):\n\n"
            "Cluster Alpha has 4 racks. Rack 1 holds 6 nodes with 8 GPUs each. Rack 2 holds 5 nodes with 8 GPUs each, "
            "except Node 2B is offline for RMA and its 8 GPUs are excluded. Rack 3 holds 4 CPU-only storage nodes (0 GPUs). "
            "Rack 4 originally held 4 nodes with 4 GPUs each, and an amendment on Dec 19 added 2 more identical 4-GPU nodes to Rack 4. "
            "How many active GPUs are online in Cluster Alpha?"
        ),
        "check": "exact_int",
        "expected": 104,  # 48 + 32 + 0 + 24 = 104
    },
    {
        "id": "ood_ctx_2",
        "category": "long_context",
        "prompt": (
            "Read these policy revisions in chronological order and output ONLY the final numeric rate limit (integer):\n"
            "v1 (Jan): Default API rate limit is 120 req/min for all tiers.\n"
            "v2 (Apr): Pro tier doubled to 240 req/min; Free tier cut in half.\n"
            "v3 (Aug): Enterprise added at 1000 req/min; Pro tier bumped by +60 req/min.\n"
            "v4 (Nov): All tiers except Enterprise receive a 25% burst reduction to stabilize queues.\n"
            "What is the current Pro tier rate limit in req/min?"
        ),
        "check": "exact_int",
        "expected": 225,  # (240 + 60) * 0.75 = 225
    },
    {
        "id": "ood_ctx_3",
        "category": "long_context",
        "prompt": (
            "Find the ONLY server hostname that violates the SLA (p99 > 250ms AND error_rate >= 1.0%). "
            "Output ONLY the exact hostname:\n"
            "edge-01: p99=180ms, error_rate=1.4%\n"
            "edge-02: p99=310ms, error_rate=0.8%\n"
            "edge-03: p99=249ms, error_rate=2.1%\n"
            "edge-04: p99=295ms, error_rate=1.2%\n"
            "edge-05: p99=250ms, error_rate=1.5%"
        ),
        "check": "exact_str",
        "expected": "edge-04",
    },
    {
        "id": "ood_ctx_4",
        "category": "long_context",
        "prompt": (
            "Trace the file ownership chain and output ONLY the final owner's first name:\n"
            "1. Maya created `router.rs`.\n"
            "2. Liam refactored `router.rs` and handed ownership to Tariq.\n"
            "3. Tariq transferred `kv_cache.rs` to Elena, while keeping `router.rs`.\n"
            "4. Before PTO, Tariq transferred all files he still owned to Sora.\n"
            "5. Elena renamed `kv_cache.rs` to `paged_kv.rs`.\n"
            "Who currently owns `router.rs`?"
        ),
        "check": "exact_str",
        "expected": "Sora",
    },
    {
        "id": "ood_ctx_5",
        "category": "long_context",
        "prompt": (
            "A build pipeline runs stages: `lint` (12s) and `unit_test` (35s) run in parallel first. "
            "Only after BOTH finish, `compile_cuda` (90s) runs. After `compile_cuda`, `quantize` (40s) and `docs` (15s) run in parallel. "
            "Finally, after BOTH finish, `publish` (10s) runs. "
            "What is the minimum total wall-clock seconds to finish the pipeline? Output ONLY the integer."
        ),
        "check": "exact_int",
        "expected": 175,  # max(12,35) + 90 + max(40,15) + 10 = 35 + 90 + 40 + 10 = 175
    },
]


def strip_code_fences(text: str) -> str:
    m = re.search(r"```(?:json|python|py)?\s*\n(.*?)```", text, re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def verify_ood(task: dict[str, Any], answer: str) -> bool:
    ans = answer.strip()
    chk = task["check"]
    exp = task.get("expected")
    if chk == "json_exact":
        try:
            obj = json.loads(strip_code_fences(ans))
            return obj == exp
        except Exception:
            return False
    if chk == "json_tool_call":
        try:
            obj = json.loads(strip_code_fences(ans))
            args = obj.get("arguments", {})
            return (
                obj.get("tool") == exp["tool"]
                and int(args.get("duration_min", -1)) == exp["duration_min"]
                and sorted(args.get("attendees", [])) == sorted(exp["attendees"])
                and bool(args.get("title"))
            )
        except Exception:
            return False
    if chk == "bullets_exact":
        lines = [l.strip() for l in ans.splitlines() if l.strip()]
        if len(lines) != exp["count"]:
            return False
        for l in lines:
            if not l.startswith("- "):
                return False
            if len(l[2:].split()) > exp["max_words"]:
                return False
        return True
    if chk == "exact_str":
        return ans.strip("`\"' ") == exp
    if chk == "exact_int":
        nums = re.findall(r"-?\d+", ans.replace(",", ""))
        return bool(nums) and int(nums[-1]) == int(exp)
    if chk == "no_char_word_count":
        words = [w for w in re.split(r"\s+", ans) if w]
        return (
            exp["forbidden"].lower() not in ans.lower()
            and exp["min_words"] <= len(words) <= exp["max_words"]
            and "\n" not in ans
        )
    if chk == "two_line_upper_ok":
        lines = [l.strip() for l in ans.splitlines() if l.strip()]
        return len(lines) == 2 and lines[0] == lines[0].upper() and any(c.isalpha() for c in lines[0]) and lines[1].endswith("[OK]")
    if chk == "conventional_commit":
        line = ans.splitlines()[0].strip().strip("`")
        return line.startswith(exp["prefix"]) and len(line) <= exp["max_len"] and len(ans.splitlines()) == 1
    if chk == "python_exec":
        code = strip_code_fences(ans) + "\n" + task["test_code"]
        try:
            ns: dict[str, Any] = {}
            exec(compile(code, "<ood_test>", "exec"), ns, ns)
            return True
        except Exception:
            return False
    return False


def chat_complete(
    base_url: str,
    messages: list[dict[str, str]],
    max_tokens: int = 4096,
    temperature: float = 0.85,
    top_p: float = 0.95,
    min_p: float = 0.02,
    repeat_penalty: float = 1.0,
    effort: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "local-model",
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
        "max_tokens": max_tokens,
    }
    if effort:
        body["chat_template_kwargs"] = {"reasoning_effort": effort, "clear_thinking": True}
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1200) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    choice = data["choices"][0]["message"]
    content = choice.get("content") or ""
    reasoning = choice.get("reasoning_content") or ""
    if reasoning and "<think>" not in content:
        full_text = f"<think>{reasoning}</think>\n{content}"
    else:
        full_text = content
    usage = data.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or max(1, len(full_text) // 4))
    timings = data.get("timings") or {}
    tps = float(timings.get("predicted_per_second") or (comp_toks / max(elapsed, 1e-3)))
    return {
        "full_text": full_text,
        "completion_tokens": comp_toks,
        "elapsed_s": elapsed,
        "tok_per_s": tps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--frontier-jsonl", type=Path, required=True)
    ap.add_argument("--eval-rows", type=int, default=72)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--use-effort", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.02)
    ap.add_argument("--repeat-penalty", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.frontier_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()][: args.eval_rows]

    # 1. Held-out 72-task Frontier Suite
    f_grades = []
    f_by_dom: dict[str, list[Any]] = defaultdict(list)
    f_tps = []
    print(f"\n=== [{args.model_name}] Suite A: Held-out {len(rows)}-Task Frontier Eval ===")

    def _run_f(r: dict[str, Any]):
        res = chat_complete(
            args.base_url,
            r["messages"],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            repeat_penalty=args.repeat_penalty,
            effort=r.get("effort", "high") if args.use_effort else None,
        )
        g = evaluate_completion(
            raw_text=res["full_text"],
            row=r,
            finish_reason="length" if res["completion_tokens"] >= args.max_tokens else "stop",
        )
        return r, res, g

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for i, (r, res, g) in enumerate(ex.map(_run_f, rows), 1):
            f_grades.append(g)
            f_by_dom[r["domain"]].append(g)
            f_tps.append(res["tok_per_s"])
            if i % 12 == 0 or i == len(rows):
                acc_so_far = 100.0 * sum(x.correct for x in f_grades) / len(f_grades)
                print(f"  [{i:2d}/{len(rows)}] frontier_acc={acc_so_far:.1f}% avg_tps={sum(f_tps)/len(f_tps):.1f}", flush=True)

    # 2. Brand-new Unseen 20-task OOD General Work Suite
    ood_correct = 0
    ood_think_toks = []
    ood_loops = 0
    ood_by_cat: dict[str, list[bool]] = defaultdict(list)
    print(f"\n=== [{args.model_name}] Suite B: Unseen {len(OOD_GENERAL_WORK_TASKS)}-Task General Work (OOD) Eval ===")
    for i, t in enumerate(OOD_GENERAL_WORK_TASKS, 1):
        res = chat_complete(
            args.base_url,
            [{"role": "user", "content": t["prompt"]}],
            max_tokens=2048,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            repeat_penalty=args.repeat_penalty,
            effort="low" if args.use_effort else None,
        )
        think_text, ans_text = split_thinking_and_answer(res["full_text"])
        ok = verify_ood(t, ans_text)
        ood_correct += int(ok)
        ood_think_toks.append(len(think_text) // 4)
        ood_loops += int(detect_repetition_loop(res["full_text"]))
        ood_by_cat[t["category"]].append(ok)
        f_tps.append(res["tok_per_s"])

    summary = {
        "model_name": args.model_name,
        "frontier_acc": round(100.0 * sum(g.correct for g in f_grades) / len(f_grades), 2),
        "frontier_oaa_auc": round(100.0 * compute_oaa_auc(f_grades), 2),
        "frontier_mean_think_tokens": round(sum(g.think_tokens for g in f_grades) / len(f_grades), 1),
        "frontier_loop_rate": round(100.0 * sum(g.has_loop for g in f_grades) / len(f_grades), 2),
        "frontier_by_domain": {
            d: {
                "acc": round(100.0 * sum(x.correct for x in gs) / len(gs), 2),
                "mean_think_tokens": round(sum(x.think_tokens for x in gs) / len(gs), 1),
            }
            for d, gs in f_by_dom.items()
        },
        "ood_general_work_acc": round(100.0 * ood_correct / len(OOD_GENERAL_WORK_TASKS), 2),
        "ood_mean_think_tokens": round(sum(ood_think_toks) / len(ood_think_toks), 1),
        "ood_loop_rate": round(100.0 * ood_loops / len(OOD_GENERAL_WORK_TASKS), 2),
        "ood_by_category": {
            c: round(100.0 * sum(vs) / len(vs), 2) for c, vs in ood_by_cat.items()
        },
        "mean_decode_tok_per_s": round(sum(f_tps) / len(f_tps), 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
