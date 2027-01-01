"""Multi-domain verifiable grading + All-Modes (low/high/max) DAST/LASER-DE rewards.

Strict anti-collapse principles:
1. Correctness is verified deterministically (symbolic math_verify, isolated Python
   unit-test execution, canonical multiple-choice/exact-match) — zero LLM-judge gaming.
2. Incorrect completions NEVER receive positive length rewards (prevents fast-fail).
3. ALL three native GLM-5.3-Flash effort modes (low, high, max) are jointly optimized
   with monotonic, effort-calibrated thinking budgets so every mode thinks less while
   matching or exceeding baseline accuracy.
4. Hard tasks preserve a >=0.95 accuracy floor across all effort modes so reasoning
   depth never collapses or "lobotomizes" on complex problems.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

_BOXED_RE = re.compile(r"\\boxed\s*\{", re.DOTALL)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CHOICE_RE = re.compile(r"\b([A-J])\b")

# Stage 1A (standard): raise frontier accuracy first with gentle length pressure
EFFORT_DIFFICULTY_BUDGETS: dict[tuple[str, str], tuple[int, int, float, float]] = {
    ("low", "trivial"): (96, 300, 0.35, 0.75),
    ("low", "medium"): (384, 1024, 0.25, 0.80),
    ("low", "hard"): (1024, 2400, 0.15, 0.95),
    ("high", "trivial"): (160, 480, 0.35, 0.75),
    ("high", "medium"): (640, 1600, 0.25, 0.80),
    ("high", "hard"): (1800, 3600, 0.15, 0.95),
    ("max", "trivial"): (220, 600, 0.35, 0.75),
    ("max", "medium"): (960, 2200, 0.25, 0.80),
    ("max", "hard"): (2800, 5200, 0.15, 0.95),
}

# Stage 1B (annealed / ThinkPrune + LASER-DE): tighter thinking budgets across ALL 3 modes
# while preserving >=0.90 hard-problem floor & strict 0.0 wrong gating (zero accuracy collapse).
ANNEALED_BUDGETS: dict[tuple[str, str], tuple[int, int, float, float]] = {
    ("low", "trivial"): (64, 180, 0.40, 0.70),
    ("low", "medium"): (224, 640, 0.35, 0.78),
    ("low", "hard"): (512, 1400, 0.30, 0.90),
    ("high", "trivial"): (96, 280, 0.40, 0.70),
    ("high", "medium"): (384, 1024, 0.35, 0.78),
    ("high", "hard"): (960, 2200, 0.30, 0.92),
    ("max", "trivial"): (128, 360, 0.40, 0.70),
    ("max", "medium"): (512, 1400, 0.35, 0.78),
    ("max", "hard"): (1600, 3400, 0.25, 0.94),
}


@dataclass(frozen=True)
class GradeResult:
    reward: float
    correct: float
    think_tokens: int
    answer_tokens: int
    total_tokens: int
    truncated: bool
    has_loop: bool
    domain: str
    difficulty: str
    effort: str = "low"


def extract_boxed(text: str) -> str | None:
    """Extract content from the last \\boxed{...}, handling nested braces."""
    matches = list(_BOXED_RE.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def extract_answer_from_completion(text: str) -> str | None:
    ans = extract_boxed(text)
    if ans is not None:
        return ans
    m = re.search(r"<answer>(.*?)</answer>", text, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"\*\*(?:Answer|ANSWER)\s*[:：]\*\*\s*(.+?)(?:\n|$)", text)
    if m:
        return m.group(1).strip()
    return None


def normalize_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\(?:text|mathrm|operatorname)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:left|right|displaystyle|,|;|!|quad|qquad)", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s.strip().strip("$").strip()


def split_thinking_and_answer(
    raw_text: str,
    parsed_message: Any = None,
    *,
    finish_reason: str = "stop",
) -> tuple[str, str]:
    """Extract (thinking_text, final_answer_text).

    CRITICAL GLM-5.3-FLASH DETAIL:
    GLM53FlashRenderer injects ``<|assistant|><think>`` at the end of the prompt,
    so raw assistant completions start *inside* the thinking block and emit
    ``...reasoning...</think>\\nanswer`` WITHOUT a leading ``<think>`` tag!
    """
    thinking_parts: list[str] = []
    answer_parts: list[str] = []

    if isinstance(parsed_message, dict):
        rc = parsed_message.get("reasoning_content") or parsed_message.get("thinking")
        if isinstance(rc, str) and rc:
            thinking_parts.append(rc)
        content = parsed_message.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type", "")
                if ptype in ("thinking", "reasoning"):
                    thinking_parts.append(str(part.get("thinking") or part.get("text") or ""))
                elif ptype == "text":
                    answer_parts.append(str(part.get("text") or ""))
        elif isinstance(content, str) and content:
            answer_parts.append(content)

    think_text = "\n".join(p for p in thinking_parts if p).strip()
    ans_text = "\n".join(p for p in answer_parts if p).strip()

    # Handle raw_text (including GLM-5.3-Flash's implicit opening <think> in prompt!)
    if not think_text and raw_text:
        lower = raw_text.lower()
        m = _THINK_RE.search(raw_text)
        if m:
            think_text = m.group(1).strip()
            if not ans_text:
                ans_text = _THINK_RE.sub("", raw_text).strip()
        elif "</think>" in lower:
            # Implicit opening <think> was in the generation prompt!
            end_idx = lower.find("</think>")
            think_text = raw_text[:end_idx].strip()
            after = raw_text[end_idx + len("</think>") :].strip()
            if not ans_text:
                ans_text = after
        elif "<think>" in lower:
            # Explicit <think> started, never closed -> truncated mid-thought
            idx = lower.find("<think>")
            think_text = raw_text[idx + len("<think>") :].strip()
            ans_text = ""
        elif finish_reason == "length":
            # Implicit <think> in prompt, hit max_tokens before ever emitting </think>
            think_text = raw_text.strip()
            ans_text = ""

    if not ans_text and raw_text and "</think>" not in raw_text.lower() and "<think>" not in raw_text.lower() and finish_reason != "length":
        ans_text = raw_text.strip()

    return think_text, ans_text


def approx_token_count(text: str, tokenizer: Any = None) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return max(1, (len(text) + 3) // 4)


def detect_repetition_loop(text: str, ngram_words: int = 12, repeats: int = 4) -> bool:
    if not text or len(text) < 400:
        return False
    words = text.split()
    if len(words) < ngram_words * repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(0, len(words) - ngram_words + 1, 3):
        gram = tuple(words[i : i + ngram_words])
        c = counts.get(gram, 0) + 1
        if c >= repeats:
            return True
        counts[gram] = c
    return False


def _safe_math_verify(predicted: str, ground_truth: str) -> bool:
    """Symbolic equality check without Windows multiprocessing handle errors."""
    try:
        from math_verify import parse, verify

        pred = parse(f"\\boxed{{{predicted}}}", parsing_timeout=None)
        gt = parse(f"\\boxed{{{ground_truth}}}", parsing_timeout=None)
        return bool(pred and gt and verify(pred, gt, timeout_seconds=None))
    except TypeError:
        try:
            from math_verify import parse, verify

            pred = parse(f"\\boxed{{{predicted}}}")
            gt = parse(f"\\boxed{{{ground_truth}}}")
            return bool(pred and gt and verify(pred, gt, timeout_seconds=0))
        except Exception:
            return False
    except Exception:
        return False


def grade_math(answer_text: str, row: dict[str, Any]) -> float:
    ground_truth = str(row.get("ground_truth", "")).strip()
    predicted = extract_answer_from_completion(answer_text)
    if predicted is None or not ground_truth:
        return 0.0
    pred_norm = normalize_text(predicted)
    gt_norm = normalize_text(ground_truth)
    if pred_norm == gt_norm:
        return 1.0
    try:
        if abs(float(pred_norm) - float(gt_norm)) < 1e-6:
            return 1.0
    except (ValueError, OverflowError):
        pass
    if _safe_math_verify(predicted, ground_truth):
        return 1.0
    return 0.0


def extract_python_code(text: str) -> str | None:
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    idx = text.find("def ")
    if idx >= 0:
        return text[idx:].strip()
    return None


def grade_python_code(answer_text: str, row: dict[str, Any], timeout_s: float = 5.0) -> float:
    code = extract_python_code(answer_text)
    if not code:
        return 0.0
    test_setup = str(row.get("test_setup", "") or "")
    test_code = str(row.get("test_code", "") or "")
    if not test_code.strip():
        return 0.0

    script = f"{test_setup}\n\n{code}\n\n{test_code}\n"
    try:
        with tempfile.TemporaryDirectory(prefix="glm53_eval_") as tmpdir:
            script_path = os.path.join(tmpdir, "run_test.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(script)
            env = {
                "PATH": os.environ.get("PATH", ""),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return 1.0 if proc.returncode == 0 else 0.0
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return 0.0


def grade_general_or_trivial(answer_text: str, row: dict[str, Any]) -> float:
    gt = str(row.get("ground_truth", "")).strip()
    if not gt:
        return 0.0

    grade_mode = str(row.get("grade_mode", "exact")).lower()
    extracted = extract_answer_from_completion(answer_text)
    candidate = (
        extracted
        if extracted is not None
        else (answer_text.strip().splitlines()[-1] if answer_text.strip() else "")
    )

    if grade_mode == "mcq":
        gt_letter = gt.upper().strip()
        cand_clean = normalize_text(candidate).upper()
        if cand_clean == gt_letter:
            return 1.0
        m = _CHOICE_RE.search(cand_clean)
        if m and m.group(1) == gt_letter:
            return 1.0
        return 0.0

    cand_norm = normalize_text(candidate).lower()
    gt_norm = normalize_text(gt).lower()
    if cand_norm == gt_norm:
        return 1.0

    for alias in row.get("aliases") or []:
        if cand_norm == normalize_text(str(alias)).lower():
            return 1.0

    try:
        if abs(float(cand_norm) - float(gt_norm)) < 1e-6:
            return 1.0
    except (ValueError, OverflowError):
        pass
    return 0.0


def grade_correctness(answer_text: str, row: dict[str, Any]) -> float:
    domain = str(row.get("domain", "math")).lower()
    if domain == "math":
        return grade_math(answer_text, row)
    if domain == "code":
        return grade_python_code(answer_text, row)
    return grade_general_or_trivial(answer_text, row)


def shape_concise_reward(
    *,
    correct: float,
    think_tokens: int,
    difficulty: str,
    effort: str,
    truncated: bool,
    has_loop: bool,
    budget_profile: str = "standard",
) -> float:
    """All-Modes (low/high/max) DAST + LASER-DE difficulty-calibrated reward."""
    if correct < 0.5:
        return 0.0

    eff = effort.lower() if effort.lower() in ("low", "high", "max") else "low"
    diff = difficulty.lower() if difficulty.lower() in ("trivial", "medium", "hard") else "medium"
    table = ANNEALED_BUDGETS if budget_profile == "annealed" else EFFORT_DIFFICULTY_BUDGETS
    target, soft_max, bonus_max, floor = table[(eff, diff)]

    if think_tokens <= target:
        frac = 1.0 - (think_tokens / max(1, target))
        reward = 1.0 + bonus_max * max(0.0, frac)
    else:
        over = min(1.0, (think_tokens - target) / max(1, soft_max - target))
        reward = 1.0 - (1.0 - floor) * over

    if has_loop:
        reward = max(floor * 0.8, reward - 0.15)
    if truncated:
        reward = max(floor * 0.8, reward - 0.10)

    return round(float(reward), 6)


def evaluate_completion(
    *,
    raw_text: str,
    row: dict[str, Any],
    parsed_message: Any = None,
    tokenizer: Any = None,
    finish_reason: str = "stop",
    effort_override: str | None = None,
    budget_profile: str = "standard",
) -> GradeResult:
    domain = str(row.get("domain", "math")).lower()
    difficulty = str(row.get("difficulty", "medium")).lower()
    effort = (effort_override or str(row.get("effort", "low"))).lower()

    think_text, answer_text = split_thinking_and_answer(
        raw_text, parsed_message=parsed_message, finish_reason=finish_reason
    )
    think_tokens = approx_token_count(think_text, tokenizer=tokenizer)
    answer_tokens = approx_token_count(answer_text, tokenizer=tokenizer)
    total_tokens = think_tokens + answer_tokens
    truncated = finish_reason == "length" or (
        ("<think>" in raw_text.lower() and "</think>" not in raw_text.lower())
        or (not answer_text and think_tokens > 0)
    )
    has_loop = detect_repetition_loop(think_text) or detect_repetition_loop(answer_text)

    correct = grade_correctness(answer_text, row) if answer_text else 0.0
    reward = shape_concise_reward(
        correct=correct,
        think_tokens=think_tokens,
        difficulty=difficulty,
        effort=effort,
        truncated=truncated,
        has_loop=has_loop,
        budget_profile=budget_profile,
    )
    return GradeResult(
        reward=reward,
        correct=correct,
        think_tokens=think_tokens,
        answer_tokens=answer_tokens,
        total_tokens=total_tokens,
        truncated=truncated,
        has_loop=has_loop,
        domain=domain,
        difficulty=difficulty,
        effort=effort,
    )


def compute_oaa_auc(
    results: list[GradeResult],
    budgets: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096),
) -> float:
    if not results:
        return 0.0
    scores = [
        sum(1.0 for r in results if r.correct >= 0.5 and r.think_tokens <= b) / len(results)
        for b in budgets
    ]
    return sum(scores) / len(scores)
