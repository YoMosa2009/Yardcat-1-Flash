#!/usr/bin/env python3
"""Build the v3-frontier all-in-one dataset for native GLM-5.3-Flash Think-Less RL.

Upgrades difficulty from warmup benchmarks to genuinely hard frontier tasks where
base GLM-5.3-Flash has real accuracy headroom across low / high / max effort modes:

1. Frontier Competition Math (hard):
   - Eval : AIME 2024 + AIME 2025 (HuggingFaceH4/aime_2024, math-ai/aime25)
   - Train: DAPO-Math-17k (BytedTsinghua-SIA/DAPO-Math-17k) + MATH Level 5
2. Frontier Algorithmic Coding & Software Engineering (hard, real Python unit tests):
   - Eval : HumanEval+ (evalplus/humanevalplus, 80x stricter edge-case test suites)
   - Train: AceCode-87K (TIGER-Lab/AceCode-87K, multi-assert Python tasks) + HumanEval+ split
3. Frontier General Reasoning, STEM, CS, Engineering & Law (hard, anti-lobotomization):
   - Eval : GPQA-Diamond (fingertap/GPQA-Diamond) + MMLU-Pro (TIGER-Lab/MMLU-Pro, 10-way A-J)
   - Train: MMLU-Pro (10-way A-J across all domains) + GPQA-Diamond (strictly disjoint)
4. Anti-Overthinking Trivial Calibration (trivial):
   - Keeps simple factual/arithmetic/CS prompts crisp (<96-220 think tokens) so hard-RL
     never causes overthinking on everyday prompts.

All 4 domains are evenly balanced across all 3 native effort modes: low / high / max.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset
from src.build_dataset import (
    SYSTEM_CODE,
    SYSTEM_MATH,
    _build_trivial_rows,
    assign_efforts_balanced,
    interleave_round_robin,
)

SYSTEM_MCQ_PRO = (
    "You are a concise, high-precision reasoning assistant. Reason clearly without rambling, "
    "then put ONLY the single answer letter inside \\boxed{}."
)
LETTERS_10 = tuple("ABCDEFGHIJ")


def _clean_dapo_prompt(raw: str) -> str:
    """Strip DAPO's default 'Answer: $Answer' wrapper so prompts match our \\boxed{} contract."""
    text = raw.strip()
    prefix = "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem."
    if text.startswith(prefix):
        text = text[len(prefix) :].strip()
    suffix = 'Remember to put your answer on its own line after "Answer:".'
    if text.endswith(suffix):
        text = text[: -len(suffix)].strip()
    return text.strip()


def _build_frontier_math(eval_n: int, train_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    eval_pool: list[dict] = []

    for repo, split in (("HuggingFaceH4/aime_2024", "train"), ("math-ai/aime25", "test")):
        ds = load_dataset(repo, split=split)
        for ex in ds:
            prob = str(ex.get("problem", "")).strip()
            ans = str(ex.get("answer", "")).strip()
            if not prob or not ans:
                continue
            eval_pool.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_MATH},
                        {"role": "user", "content": prob},
                    ],
                    "ground_truth": ans,
                    "domain": "math",
                    "difficulty": "hard",
                    "source": repo,
                }
            )
    rng.shuffle(eval_pool)
    eval_rows = eval_pool[:eval_n]

    # Stream DAPO-Math-17k so download is instant and memory stays low
    dapo_pool: list[dict] = []
    seen_q: set[str] = {r["messages"][-1]["content"] for r in eval_rows}
    stream = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train", streaming=True)
    for i, ex in enumerate(stream):
        if i >= 2000:
            break
        prompt_list = ex.get("prompt") or []
        if not prompt_list or not isinstance(prompt_list, list):
            continue
        raw_q = str(prompt_list[0].get("content", "")).strip()
        q = _clean_dapo_prompt(raw_q)
        gt = str((ex.get("reward_model") or {}).get("ground_truth", "")).strip()
        if not q or not gt or len(gt) > 40 or q in seen_q:
            continue
        seen_q.add(q)
        dapo_pool.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_MATH},
                    {"role": "user", "content": q},
                ],
                "ground_truth": gt,
                "domain": "math",
                "difficulty": "hard",
                "source": "dapo_math_17k",
            }
        )
    rng.shuffle(dapo_pool)
    train_rows = dapo_pool[:train_n]
    return eval_rows, train_rows


def _build_frontier_code(eval_n: int, train_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed + 11)

    # HumanEval+ (disjoint eval + extra train)
    he_ds = list(load_dataset("evalplus/humanevalplus", split="test"))
    rng.shuffle(he_ds)

    def _convert_he(ex: dict) -> dict | None:
        prompt = str(ex.get("prompt", "")).strip()
        entry = str(ex.get("entry_point", "")).strip()
        test_body = str(ex.get("test", "")).strip()
        if not prompt or not entry or not test_body:
            return None
        user_msg = (
            f"Complete the following Python function so it handles all edge cases accurately. "
            f"Return the complete function (including any needed imports) inside a single ```python ... ``` block.\n\n"
            f"```python\n{prompt}\n```"
        )
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_CODE},
                {"role": "user", "content": user_msg},
            ],
            "test_setup": "",
            "test_code": f"{test_body}\n\ncheck({entry})\n",
            "domain": "code",
            "difficulty": "hard",
            "source": f"humanevalplus/{ex.get('task_id')}",
        }

    he_converted = [c for c in (_convert_he(x) for x in he_ds) if c is not None]
    eval_rows = he_converted[:eval_n]
    train_pool = list(he_converted[eval_n : eval_n + 40])

    # Stream AceCode-87K for diverse, multi-assert algorithmic Python tasks
    ace_stream = load_dataset("TIGER-Lab/AceCode-87K", split="train", streaming=True)
    ace_pool: list[dict] = []
    for i, ex in enumerate(ace_stream):
        if i >= 1800 or len(ace_pool) >= train_n * 2:
            break
        q = str(ex.get("question", "")).strip()
        tests = ex.get("test_cases") or []
        if not q or len(tests) < 3 or len(q) > 2500:
            continue
        # Ensure pure assertion tests without unsafe I/O
        joined_tests = "\n".join(str(t) for t in tests[:10])
        if "assert " not in joined_tests or "open(" in joined_tests or "requests." in joined_tests:
            continue
        example_assert = f"\n\nExample test:\n```python\n{tests[0]}\n```"
        ace_pool.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_CODE},
                    {"role": "user", "content": f"{q}{example_assert}"},
                ],
                "test_setup": "",
                "test_code": joined_tests,
                "domain": "code",
                "difficulty": "hard",
                "source": f"acecode/{ex.get('id')}",
            }
        )
    rng.shuffle(ace_pool)
    train_pool.extend(ace_pool)
    rng.shuffle(train_pool)
    return eval_rows, train_pool[:train_n]


def _build_frontier_general(eval_n: int, train_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed + 22)

    # 1. GPQA-Diamond (PhD-level STEM & reasoning)
    gpqa_ds = list(load_dataset("fingertap/GPQA-Diamond", split="test"))
    rng.shuffle(gpqa_ds)
    gpqa_rows: list[dict] = []
    for ex in gpqa_ds:
        q = str(ex.get("question", "")).strip()
        ans = str(ex.get("answer", "")).strip().upper()
        if not q or ans not in ("A", "B", "C", "D"):
            continue
        gpqa_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_MCQ_PRO},
                    {"role": "user", "content": q},
                ],
                "ground_truth": ans,
                "grade_mode": "mcq",
                "domain": "general",
                "difficulty": "hard",
                "source": "gpqa_diamond",
            }
        )

    # 2. MMLU-Pro (10-way A-J hard reasoning across all disciplines)
    mmlu_pro_ds = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    rng.shuffle(mmlu_pro_ds)
    mmlu_pro_rows: list[dict] = []
    for ex in mmlu_pro_ds:
        q = str(ex.get("question", "")).strip()
        opts = ex.get("options") or []
        ans = str(ex.get("answer", "")).strip().upper()
        if not q or not opts or len(opts) > 10 or ans not in LETTERS_10[: len(opts)]:
            continue
        formatted_opts = "\n".join(f"{LETTERS_10[i]}. {opt}" for i, opt in enumerate(opts))
        cat = str(ex.get("category", "general"))
        mmlu_pro_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_MCQ_PRO},
                    {"role": "user", "content": f"{q}\n\n{formatted_opts}"},
                ],
                "ground_truth": ans,
                "grade_mode": "mcq",
                "domain": "general",
                "difficulty": "hard",
                "source": f"mmlu_pro/{cat}",
            }
        )

    eval_gpqa_n = eval_n // 2
    eval_mmlu_n = eval_n - eval_gpqa_n
    eval_rows = gpqa_rows[:eval_gpqa_n] + mmlu_pro_rows[:eval_mmlu_n]

    train_gpqa = gpqa_rows[eval_gpqa_n : eval_gpqa_n + 45]
    train_mmlu = mmlu_pro_rows[eval_mmlu_n : eval_mmlu_n + (train_n - len(train_gpqa))]
    train_rows = train_gpqa + train_mmlu
    rng.shuffle(eval_rows)
    rng.shuffle(train_rows)
    return eval_rows, train_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/v3_frontier_rl.jsonl"))
    parser.add_argument("--eval-per-domain", type=int, default=18, help="Divisible by 3 for low/high/max.")
    parser.add_argument("--train-hard-per-domain", type=int, default=150, help="Divisible by 3.")
    parser.add_argument("--train-trivial", type=int, default=90, help="Divisible by 3.")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    print("Loading Frontier Math (AIME 2024/2025 + DAPO-Math-17k)...", flush=True)
    math_eval, math_train = _build_frontier_math(args.eval_per_domain, args.train_hard_per_domain, args.seed)
    print(f"  math: {len(math_eval)} eval, {len(math_train)} train", flush=True)

    print("Loading Frontier Code (HumanEval+ + AceCode-87K)...", flush=True)
    code_eval, code_train = _build_frontier_code(args.eval_per_domain, args.train_hard_per_domain, args.seed)
    print(f"  code: {len(code_eval)} eval, {len(code_train)} train", flush=True)

    print("Loading Frontier General (GPQA-Diamond + MMLU-Pro 10-way)...", flush=True)
    gen_eval, gen_train = _build_frontier_general(args.eval_per_domain, args.train_hard_per_domain, args.seed)
    print(f"  general: {len(gen_eval)} eval, {len(gen_train)} train", flush=True)

    print("Building Anti-Overthinking Trivial Calibration slice...", flush=True)
    triv_eval, triv_train = _build_trivial_rows(args.eval_per_domain, args.train_trivial, args.seed)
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
        f"\nWrote {len(eval_rows)} held-out frontier eval rows + {len(train_rows)} balanced train rows "
        f"(all 3 modes: low/high/max = {len(eval_rows) + len(train_rows)} total) -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
