#!/usr/bin/env python3
"""Build the balanced, all-in-one generalization dataset for GLM-5.3-Flash Think-Less RL.

Domains included (strictly safe, general-purpose, anti-lobotomization mix):
1. Math (Hard MATH Level 4-5 + Medium GSM8K) -> symbolic math_verify grading
2. Coding & Software Algorithms (MBPP sanitized/full) -> real Python subprocess unit tests
3. General Reasoning, STEM, CS & Defensive Secure Coding (ARC-Challenge + MMLU STEM/CS/Security MCQ)
4. Anti-Overthinking Trivial Calibration (deterministic facts, arithmetic, Python/CS basics)

Output layout matches Fireworks cookbook conventions:
- First `eval_rows` rows: stratified held-out test split (never seen during training)
- Remaining `train_rows` rows: round-robin interleaved training split across all 4 domains
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset
from training.examples.rl.deepmath.prepare_math import SUBJECTS as MATH_SUBJECTS
from training.examples.rl.deepmath.prepare_math import boxes_agree, last_boxed

SYSTEM_MATH = (
    "You are a concise, high-precision reasoning assistant. Think only as much as needed "
    "to be certain, then put your final answer inside \\boxed{}."
)
SYSTEM_CODE = (
    "You are a concise, expert software engineer. Think briefly and clearly, then output a "
    "clean, complete Python implementation inside a single ```python ... ``` code block "
    "matching the exact function signature requested."
)
SYSTEM_MCQ = (
    "You are a concise, high-precision reasoning assistant. Reason clearly without rambling, "
    "then put ONLY the single answer letter (A, B, C, or D) inside \\boxed{}."
)
SYSTEM_TRIVIAL = (
    "You are a concise, accurate assistant. For straightforward questions, keep thinking "
    "minimal and put your exact final answer inside \\boxed{}."
)

LETTERS = ("A", "B", "C", "D")


def _build_math_rows(eval_n: int, train_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)

    def _load_hendrycks(split: str) -> list[dict]:
        rows: list[dict] = []
        for subj in MATH_SUBJECTS:
            ds = load_dataset("EleutherAI/hendrycks_math", subj, split=split)
            for ex in ds:
                if ex.get("level") not in ("Level 4", "Level 5"):
                    continue
                ans = last_boxed(ex["solution"])
                if not ans or len(ans) > 40 or not boxes_agree(ex["solution"]):
                    continue
                rows.append(
                    {
                        "messages": [
                            {"role": "system", "content": SYSTEM_MATH},
                            {"role": "user", "content": ex["problem"]},
                        ],
                        "ground_truth": ans,
                        "domain": "math",
                        "difficulty": "hard",
                        "source": f"hendrycks_math/{subj}",
                    }
                )
        rng.shuffle(rows)
        return rows

    def _load_gsm8k(split: str) -> list[dict]:
        ds = load_dataset("openai/gsm8k", "main", split=split)
        rows: list[dict] = []
        for ex in ds:
            m = re.search(r"####\s*(.+)$", ex["answer"].strip())
            if not m:
                continue
            gt = m.group(1).strip().replace(",", "")
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_MATH},
                        {"role": "user", "content": ex["question"]},
                    ],
                    "ground_truth": gt,
                    "domain": "math",
                    "difficulty": "medium",
                    "source": "gsm8k",
                }
            )
        rng.shuffle(rows)
        return rows

    hard_eval = _load_hendrycks("test")
    med_eval = _load_gsm8k("test")
    hard_train = _load_hendrycks("train")
    med_train = _load_gsm8k("train")

    eval_hard_n = (eval_n * 2) // 3
    eval_med_n = eval_n - eval_hard_n
    train_hard_n = (train_n * 2) // 3
    train_med_n = train_n - train_hard_n

    eval_rows = hard_eval[:eval_hard_n] + med_eval[:eval_med_n]
    train_rows = hard_train[:train_hard_n] + med_train[:train_med_n]
    rng.shuffle(eval_rows)
    rng.shuffle(train_rows)
    return eval_rows, train_rows


def _extract_fn_signature(code: str) -> str | None:
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("def ") and s.endswith(":"):
            return s
    return None


def _build_code_rows(eval_n: int, train_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed + 101)
    ds_train = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train"))
    ds_val = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="validation"))
    ds_test = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    # Add full split train rows if sanitized train isn't large enough
    if len(ds_train) + len(ds_val) < train_n:
        ds_full_train = list(load_dataset("google-research-datasets/mbpp", "full", split="train"))
        seen_ids = {int(x["task_id"]) for x in ds_train + ds_val + ds_test}
        for x in ds_full_train:
            if int(x["task_id"]) not in seen_ids:
                ds_train.append(x)

    def _convert(items: list[dict]) -> list[dict]:
        out: list[dict] = []
        for ex in items:
            prompt = ex.get("prompt") or ex.get("text") or ""
            ref_code = ex.get("code") or ""
            tests = ex.get("test_list") or []
            if not prompt or not tests:
                continue
            sig = _extract_fn_signature(ref_code)
            sig_hint = f"\n\nUse this exact function signature:\n```python\n{sig}\n```" if sig else ""
            example_assert = f"\n\nExample check:\n```python\n{tests[0]}\n```"
            test_setup = "\n".join(ex.get("test_imports") or [])
            if ex.get("test_setup_code"):
                test_setup = (test_setup + "\n" + str(ex["test_setup_code"])).strip()
            test_code = "\n".join(str(t) for t in tests)
            difficulty = "hard" if len(ref_code.splitlines()) >= 12 else "medium"
            out.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_CODE},
                        {"role": "user", "content": f"{prompt.strip()}{sig_hint}{example_assert}"},
                    ],
                    "test_setup": test_setup,
                    "test_code": test_code,
                    "domain": "code",
                    "difficulty": difficulty,
                    "source": f"mbpp/{ex.get('task_id')}",
                }
            )
        rng.shuffle(out)
        return out

    eval_rows = _convert(ds_test)[:eval_n]
    train_rows = _convert(ds_train + ds_val)[:train_n]
    return eval_rows, train_rows


def _build_general_rows(eval_n: int, train_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed + 202)

    def _format_arc(split: str) -> list[dict]:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
        out: list[dict] = []
        for ex in ds:
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            if len(labels) != 4:
                continue
            # Normalize numeric 1-4 labels to A-D
            if labels == ["1", "2", "3", "4"]:
                mapping = {"1": "A", "2": "B", "3": "C", "4": "D"}
                ans = mapping.get(ex["answerKey"], "")
                labels = list(LETTERS)
            else:
                ans = ex["answerKey"].upper()
            if ans not in LETTERS:
                continue
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            out.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_MCQ},
                        {"role": "user", "content": f"{ex['question'].strip()}\n\n{opts}"},
                    ],
                    "ground_truth": ans,
                    "grade_mode": "mcq",
                    "domain": "general",
                    "difficulty": "medium",
                    "source": "arc_challenge",
                }
            )
        rng.shuffle(out)
        return out

    def _format_mmlu(subject: str, split: str, difficulty: str) -> list[dict]:
        ds = load_dataset("cais/mmlu", subject, split=split)
        out: list[dict] = []
        for ex in ds:
            choices = ex["choices"]
            ans_idx = int(ex["answer"])
            if len(choices) != 4 or not (0 <= ans_idx < 4):
                continue
            opts = "\n".join(f"{LETTERS[i]}. {choices[i]}" for i in range(4))
            out.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_MCQ},
                        {"role": "user", "content": f"{ex['question'].strip()}\n\n{opts}"},
                    ],
                    "ground_truth": LETTERS[ans_idx],
                    "grade_mode": "mcq",
                    "domain": "general",
                    "difficulty": difficulty,
                    "source": f"mmlu/{subject}",
                }
            )
        rng.shuffle(out)
        return out

    arc_test = _format_arc("test")
    arc_train = _format_arc("train") + _format_arc("validation")

    # MMLU subjects covering CS, software engineering, formal logic, STEM, and defensive security theory
    mmlu_subjects = [
        ("college_computer_science", "hard"),
        ("computer_security", "medium"),
        ("formal_logic", "hard"),
        ("conceptual_physics", "medium"),
        ("high_school_computer_science", "medium"),
    ]
    mmlu_eval_pool: list[dict] = []
    mmlu_train_pool: list[dict] = []
    for subj, diff in mmlu_subjects:
        items = _format_mmlu(subj, "test", diff)
        cut = max(3, len(items) // 5)
        mmlu_eval_pool.extend(items[:cut])
        mmlu_train_pool.extend(items[cut:])
    rng.shuffle(mmlu_eval_pool)
    rng.shuffle(mmlu_train_pool)

    eval_mmlu_n = eval_n // 2
    eval_rows = mmlu_eval_pool[:eval_mmlu_n] + arc_test[: eval_n - eval_mmlu_n]
    train_mmlu_n = train_n // 2
    train_rows = mmlu_train_pool[:train_mmlu_n] + arc_train[: train_n - train_mmlu_n]
    rng.shuffle(eval_rows)
    rng.shuffle(train_rows)
    return eval_rows, train_rows


def _build_trivial_rows(eval_n: int, train_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Deterministic anti-overthinking calibration tasks (easy arithmetic, CS basics, facts)."""
    rng = random.Random(seed + 303)
    rows: list[dict] = []

    # 1. Clean arithmetic & unit conversions (no trickery, purely anti-overthinking)
    for _ in range(max(120, eval_n + train_n)):
        kind = rng.choice(["add", "sub", "mul", "mod", "pow2", "hex", "len", "slice"])
        if kind == "add":
            a, b = rng.randint(12, 499), rng.randint(12, 499)
            q, gt = f"What is {a} + {b}?", str(a + b)
        elif kind == "sub":
            a = rng.randint(100, 999)
            b = rng.randint(10, a - 1)
            q, gt = f"What is {a} - {b}?", str(a - b)
        elif kind == "mul":
            a, b = rng.randint(3, 25), rng.randint(3, 19)
            q, gt = f"What is {a} * {b}?", str(a * b)
        elif kind == "mod":
            a, b = rng.randint(20, 250), rng.randint(3, 13)
            q, gt = f"What is the remainder when {a} is divided by {b}?", str(a % b)
        elif kind == "pow2":
            p = rng.randint(2, 16)
            q, gt = f"What is 2^{p}?", str(2**p)
        elif kind == "hex":
            n = rng.randint(16, 255)
            q, gt = f"Convert decimal {n} to uppercase hexadecimal (without the 0x prefix).", format(n, "X")
        elif kind == "len":
            word = rng.choice(["algorithm", "quantization", "transformer", "compiler", "database", "kubernetes", "memory", "pipeline", "protocol", "network"])
            q, gt = f"How many letters are in the English word '{word}'?", str(len(word))
        else:
            nums = [rng.randint(1, 30) for _ in range(5)]
            idx = rng.randint(0, 4)
            q, gt = f"In Python, what does `{nums}[{idx}]` evaluate to?", str(nums[idx])

        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_TRIVIAL},
                    {"role": "user", "content": q},
                ],
                "ground_truth": gt,
                "grade_mode": "exact",
                "domain": "trivial",
                "difficulty": "trivial",
                "source": f"trivial/{kind}",
            }
        )

    # 2. Core CS / software / defensive basics (crisp exact answers)
    static_cs = [
        ("What HTTP status code means 'Not Found'?", "404", []),
        ("What HTTP status code means 'Unauthorized'?", "401", []),
        ("What HTTP status code means 'Too Many Requests'?", "429", []),
        ("What is the average-case time complexity of hash table lookup in Big-O notation?", "O(1)", ["O(1)"]),
        ("What is the worst-case time complexity of binary search on a sorted array of n elements?", "O(log n)", ["O(log(n))"]),
        ("What is the worst-case time complexity of merge sort on n elements?", "O(n log n)", ["O(nlogn)", "O(n log(n))"]),
        ("What default TCP port does HTTPS use?", "443", []),
        ("What default TCP port does SSH use?", "22", []),
        ("How many bits are in 1 byte?", "8", []),
        ("How many bytes are in 1 KiB (kibibyte)?", "1024", []),
        ("In SQL, what parameterized technique prevents SQL injection? Answer in two words.", "prepared statements", ["parameterized queries"]),
        ("In Python, what built-in function returns the number of items in a list?", "len", ["len()"]),
        ("In Git, what command creates and switches to a new branch named `dev` using `git switch`?", "git switch -c dev", []),
        ("What data structure operates in FIFO (First-In, First-Out) order?", "queue", ["a queue"]),
        ("What data structure operates in LIFO (Last-In, First-Out) order?", "stack", ["a stack"]),
        ("In IEEE 754, how many bits does a standard float32 (`single` precision) use?", "32", []),
    ]
    for q, gt, aliases in static_cs:
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_TRIVIAL},
                    {"role": "user", "content": q},
                ],
                "ground_truth": gt,
                "aliases": aliases,
                "grade_mode": "exact",
                "domain": "trivial",
                "difficulty": "trivial",
                "source": "trivial/cs_basics",
            }
        )

    # Deduplicate by user prompt
    seen: set[str] = set()
    deduped: list[dict] = []
    for r in rows:
        u = r["messages"][-1]["content"]
        if u not in seen:
            seen.add(u)
            deduped.append(r)

    rng.shuffle(deduped)
    eval_rows = deduped[:eval_n]
    train_rows = deduped[eval_n : eval_n + train_n]
    return eval_rows, train_rows


def assign_efforts_balanced(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign low / high / max effort modes evenly across every domain bucket."""
    efforts = ("low", "high", "max")
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        copy = dict(row)
        copy["effort"] = efforts[idx % 3]
        out.append(copy)
    return out


def interleave_round_robin(buckets: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    max_len = max((len(b) for b in buckets), default=0)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                out.append(b[i])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/all_in_one_rl.jsonl"))
    parser.add_argument("--eval-per-domain", type=int, default=12, help="Held-out eval rows per domain (divisible by 3 for low/high/max).")
    parser.add_argument("--train-per-domain", type=int, default=90, help="Training rows per domain (divisible by 3 for low/high/max).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading Math (MATH L4-5 + GSM8K)...", flush=True)
    math_eval, math_train = _build_math_rows(args.eval_per_domain, args.train_per_domain, args.seed)
    print(f"  math: {len(math_eval)} eval, {len(math_train)} train", flush=True)

    print("Loading Code (MBPP unit-tested Python)...", flush=True)
    code_eval, code_train = _build_code_rows(args.eval_per_domain, args.train_per_domain, args.seed)
    print(f"  code: {len(code_eval)} eval, {len(code_train)} train", flush=True)

    print("Loading General Reasoning / CS / Defensive Security (ARC-C + MMLU)...", flush=True)
    gen_eval, gen_train = _build_general_rows(args.eval_per_domain, args.train_per_domain, args.seed)
    print(f"  general: {len(gen_eval)} eval, {len(gen_train)} train", flush=True)

    print("Building Anti-Overthinking Trivial Calibration split...", flush=True)
    triv_eval, triv_train = _build_trivial_rows(args.eval_per_domain, args.train_per_domain, args.seed)
    print(f"  trivial: {len(triv_eval)} eval, {len(triv_train)} train", flush=True)

    eval_rows = interleave_round_robin(
        [
            assign_efforts_balanced(math_eval),
            assign_efforts_balanced(code_eval),
            assign_efforts_balanced(gen_eval),
            assign_efforts_balanced(triv_eval),
        ]
    )
    train_rows = interleave_round_robin(
        [
            assign_efforts_balanced(math_train),
            assign_efforts_balanced(code_train),
            assign_efforts_balanced(gen_train),
            assign_efforts_balanced(triv_train),
        ]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in eval_rows + train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"\nWrote {len(eval_rows)} held-out eval rows + {len(train_rows)} balanced train rows "
        f"(all 3 effort modes: low/high/max x 4 domains = {len(eval_rows) + len(train_rows)} total) -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
