"""Smoke tests for multi-domain verifiable grading & DAST/LASER-DE reward shaping."""

from src.rewards import compute_oaa_auc, evaluate_completion


def test_math_and_conciseness():
    row = {"domain": "math", "difficulty": "hard", "ground_truth": "42"}
    short_ok = evaluate_completion(raw_text="<think>6*7=42</think>\n\\boxed{42}", row=row)
    long_distinct = " ".join(f"reasoning_step_{i}" for i in range(1800))
    long_ok = evaluate_completion(raw_text=f"<think>{long_distinct}</think>\n\\boxed{{42}}", row=row)
    loop_ok = evaluate_completion(raw_text=f"<think>{'wait let me check again ' * 400}</think>\n\\boxed{{42}}", row=row)
    short_wrong = evaluate_completion(raw_text="<think>guess</think>\n\\boxed{41}", row=row)

    assert short_ok.correct == 1.0
    assert long_ok.correct == 1.0 and not long_ok.has_loop
    assert loop_ok.has_loop and loop_ok.reward < long_ok.reward
    assert short_wrong.correct == 0.0
    assert short_wrong.reward == 0.0, "Wrong answer must NEVER receive positive length reward"
    assert short_ok.reward > long_ok.reward >= 0.95, "Hard prompt must keep high floor (>=0.95) even when long"


def test_code_unit_tests():
    row = {
        "domain": "code",
        "difficulty": "medium",
        "test_setup": "",
        "test_code": "assert add_two(2, 3) == 5\nassert add_two(-1, 1) == 0",
    }
    ok = evaluate_completion(
        raw_text="<think>Simple sum.</think>\n```python\ndef add_two(a, b):\n    return a + b\n```",
        row=row,
    )
    bad = evaluate_completion(
        raw_text="<think>Wrong.</think>\n```python\ndef add_two(a, b):\n    return a - b\n```",
        row=row,
    )
    assert ok.correct == 1.0 and ok.reward > 1.0
    assert bad.correct == 0.0 and bad.reward == 0.0


def test_trivial_overthinking_penalty_and_general_mcq():
    triv_row = {"domain": "trivial", "difficulty": "trivial", "ground_truth": "404", "grade_mode": "exact"}
    crisp = evaluate_completion(raw_text="<think>HTTP Not Found is 404.</think>\n\\boxed{404}", row=triv_row)
    bloated = evaluate_completion(raw_text=f"<think>{'wait let me check ' * 600}</think>\n\\boxed{{404}}", row=triv_row)
    assert crisp.correct == 1.0 and bloated.correct == 1.0
    assert crisp.reward > 1.25 and bloated.reward < 0.85

    mcq_row = {"domain": "general", "difficulty": "medium", "ground_truth": "C", "grade_mode": "mcq"}
    mcq_ok = evaluate_completion(raw_text="<think>C is right.</think>\n\\boxed{C}", row=mcq_row)
    assert mcq_ok.correct == 1.0

    auc = compute_oaa_auc([crisp, bloated, mcq_ok])
    assert 0.5 < auc <= 1.0


def test_all_effort_modes_monotonic():
    row = {"domain": "math", "difficulty": "medium", "ground_truth": "100"}
    # Distinct ~500-token chain (non-looping): tighter budget in low, roomy in high & max
    distinct_chain = " ".join(f"thought_{i}" for i in range(260))
    text = f"<think>{distinct_chain}</think>\n\\boxed{{100}}"
    r_low = evaluate_completion(raw_text=text, row=row, effort_override="low")
    r_high = evaluate_completion(raw_text=text, row=row, effort_override="high")
    r_max = evaluate_completion(raw_text=text, row=row, effort_override="max")
    assert r_low.correct == r_high.correct == r_max.correct == 1.0
    assert r_low.reward < r_high.reward < r_max.reward


def test_glm53_implicit_think_tag():
    """GLM53FlashRenderer injects <think> in prompt, so completions only emit </think>."""
    row = {"domain": "trivial", "difficulty": "trivial", "ground_truth": "404", "grade_mode": "exact"}
    short_glm = evaluate_completion(
        raw_text="HTTP Not Found is 404.</think>\n\\boxed{404}",
        row=row,
        effort_override="low",
    )
    long_glm = evaluate_completion(
        raw_text=f"{' '.join(f'check_{i}' for i in range(180))}</think>\n\\boxed{{404}}",
        row=row,
        effort_override="low",
    )
    trunc_glm = evaluate_completion(
        raw_text="Still thinking about 404 without closing tag...",
        row=row,
        finish_reason="length",
        effort_override="low",
    )
    assert short_glm.correct == 1.0 and short_glm.think_tokens > 0
    assert long_glm.correct == 1.0 and long_glm.think_tokens > short_glm.think_tokens
    assert short_glm.reward > long_glm.reward, "Different think lengths MUST create RL variance!"
    assert trunc_glm.truncated and trunc_glm.correct == 0.0 and trunc_glm.reward == 0.0


if __name__ == "__main__":
    test_math_and_conciseness()
    test_code_unit_tests()
    test_trivial_overthinking_penalty_and_general_mcq()
    test_all_effort_modes_monotonic()
    test_glm53_implicit_think_tag()
    print("ALL REWARD & ALL-EFFORT-MODE TESTS PASSED!")
