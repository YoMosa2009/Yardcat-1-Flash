#!/usr/bin/env python3
"""Fireworks Free-Tier RL Trainer for Native GLM-5.3-Flash (Think-Less, All-in-One).

Uses Fireworks Serverless Async RL (`async_rl_loop_serverless`) with:
- Base model: `accounts/fireworks/models/glm-5p3-flash`
- Renderer: `glm53_flash_low` (pins `Reasoning Effort: Low`, matching local serving)
- Advantages: Dr. GRPO mean-only unbiased advantages (removes difficulty-std bias)
- Clipping: DAPO Clip-Higher (`eps_clip=0.2`, `eps_clip_high=0.28`)
- Automatic MoE Router Replay (R3) on Fireworks serverless pool
- Multi-domain verifiable grading (Math + Python unit tests + General/CS + Trivial)
- DAST + LASER-DE difficulty-calibrated concise-intelligence rewards
- Rich Pareto audit logging (per-domain accuracy, thinking tokens, accuracy/1k tok, OAA AUC)
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

import src.win_compat  # noqa: F401 - POSIX resource shim on Windows

from training.recipes.experiment import async_rl_loop_serverless
from training.recipes.experiment.async_rl_loop_serverless import Config, run_sampling_preflight
from training.renderer import get_text_content
from training.utils import WandBConfig, build_renderer, load_jsonl_dataset, prepare_sampling_messages
from training.utils.progress import TerminalProgress, progress_stop
from training.utils.rl.heldout import HeldoutRuns, make_heldout_evaluation
from training.utils.rl.losses import has_reward_variance
from training.utils.rl.rollout import RolloutRun, single_turn_renderer_rollout
from training.utils.rl.rollout.setup import RolloutFn, RolloutSetup

from src.rewards import GradeResult, compute_oaa_auc, evaluate_completion


def mean_only_advantages(rewards: list[float]) -> list[float]:
    """Dr. GRPO unbiased advantages: R_i - mean(R) (no std division bias)."""
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def make_all_in_one_rollout_fn(
    setup: RolloutSetup,
    *,
    effort_mode: str = "all",
    budget_profile: str = "standard",
) -> RolloutFn:
    """Single-turn multi-effort rollout across low / high / max + DAST/LASER-DE grading."""
    renderers = {
        eff: build_renderer(
            setup.tokenizer, setup.tokenizer_id, f"glm53_flash_{eff}", load_image_processor=False
        )
        for eff in ("low", "high", "max")
    }
    sampler = setup.sampler

    def _resolve_effort(row: dict[str, Any]) -> str:
        if effort_mode in ("low", "high", "max"):
            return effort_mode
        eff = str(row.get("effort", "low")).lower()
        return eff if eff in renderers else "low"

    async def rollout_fn(row: dict[str, Any]) -> RolloutRun | None:
        eff = _resolve_effort(row)
        renderer = renderers[eff]
        captured: list[GradeResult] = []

        async def grade(r: dict[str, Any], message: Any, _parse_success: bool) -> float:
            raw_text = get_text_content(message)
            res = await asyncio.to_thread(
                evaluate_completion,
                raw_text=raw_text,
                row=r,
                parsed_message=message,
                tokenizer=setup.tokenizer,
                effort_override=eff,
                budget_profile=budget_profile,
            )
            captured.append(res)
            return res.reward

        run = await single_turn_renderer_rollout(
            row,
            renderer=renderer,
            sample_with_prompt_tokens=sampler.sample_with_prompt_tokens,
            message_builder=lambda r: prepare_sampling_messages(r.get("messages", [])),
            reward_fn=grade,
            sample_kwargs=setup.sample_kwargs,
            tokenizer=setup.tokenizer,
        )
        if run is not None and run.segments:
            seg = run.segments[0]
            # Re-grade once ONLY if we didn't capture thinking or if seg was truncated by length
            res = captured[-1] if captured else None
            if res is None or res.think_tokens == 0 or seg.finish_reason == "length":
                res = await asyncio.to_thread(
                    evaluate_completion,
                    raw_text=seg.text,
                    row=row,
                    tokenizer=setup.tokenizer,
                    finish_reason=seg.finish_reason,
                    effort_override=eff,
                    budget_profile=budget_profile,
                )
                seg.reward = res.reward
            run.metadata = {
                **(run.metadata or {}),
                "grade": {
                    "reward": res.reward,
                    "correct": res.correct,
                    "think_tokens": res.think_tokens,
                    "answer_tokens": res.answer_tokens,
                    "total_tokens": res.total_tokens,
                    "truncated": res.truncated,
                    "has_loop": res.has_loop,
                    "domain": res.domain,
                    "difficulty": res.difficulty,
                    "effort": res.effort,
                },
            }
        return run

    return rollout_fn


def all_in_one_eval_metrics(
    rows: Sequence[Mapping[str, Any]],
    runs: HeldoutRuns,
) -> dict[str, float]:
    """Compute per-domain & per-effort accuracy, thinking tokens, accuracy/1k tok, & OAA AUC."""
    expected = sum(len(row_runs) for row_runs in runs)
    grades: list[GradeResult] = []
    by_domain: dict[str, list[GradeResult]] = defaultdict(list)
    by_effort: dict[str, list[GradeResult]] = defaultdict(list)

    for row, row_runs in zip(rows, runs):
        domain = str(row.get("domain", "math")).lower()
        difficulty = str(row.get("difficulty", "medium")).lower()
        effort = str(row.get("effort", "low")).lower()
        for run in row_runs:
            if run is None or not run.segments:
                continue
            gdict = (run.metadata or {}).get("grade")
            if isinstance(gdict, dict):
                gr = GradeResult(**gdict)
            else:
                seg = run.segments[0]
                gr = GradeResult(
                    reward=seg.reward,
                    correct=1.0 if seg.reward >= 0.7 else 0.0,
                    think_tokens=0,
                    answer_tokens=len(seg.tokens),
                    total_tokens=len(seg.tokens),
                    truncated=seg.finish_reason == "length",
                    has_loop=False,
                    domain=domain,
                    difficulty=difficulty,
                    effort=effort,
                )
            grades.append(gr)
            by_domain[gr.domain].append(gr)
            by_effort[gr.effort].append(gr)

    n = len(grades)
    if not expected or not n:
        return {"eval/accuracy": 0.0, "eval/samples": 0.0}

    acc = sum(g.correct for g in grades) / expected
    mean_reward = sum(g.reward for g in grades) / expected
    mean_think = sum(g.think_tokens for g in grades) / n
    mean_total = sum(g.total_tokens for g in grades) / n
    trunc_rate = sum(1.0 for g in grades if g.truncated) / n
    loop_rate = sum(1.0 for g in grades if g.has_loop) / n
    acc_per_1k = (acc * 1000.0) / max(1.0, mean_total)

    metrics: dict[str, float] = {
        "eval/accuracy": acc,
        "eval/reward": mean_reward,
        "eval/mean_think_tokens": mean_think,
        "eval/mean_total_tokens": mean_total,
        "eval/accuracy_per_1k_tokens": acc_per_1k,
        "eval/oaa_auc": compute_oaa_auc(grades),
        "eval/truncation_rate": trunc_rate,
        "eval/loop_rate": loop_rate,
        "eval/samples": float(n),
        "eval/return_ratio": n / expected,
    }
    for dom, dgrades in by_domain.items():
        metrics[f"eval/acc_{dom}"] = sum(g.correct for g in dgrades) / len(dgrades)
        metrics[f"eval/think_{dom}"] = sum(g.think_tokens for g in dgrades) / len(dgrades)
    for eff, egrades in by_effort.items():
        metrics[f"eval/acc_effort_{eff}"] = sum(g.correct for g in egrades) / len(egrades)
        metrics[f"eval/think_effort_{eff}"] = sum(g.think_tokens for g in egrades) / len(egrades)
    return metrics


def promote_from_result(result_path: Path, output_model_id: str, base_model: str) -> None:
    from fireworks.training.sdk import FireworksClient

    result = json.loads(result_path.read_text(encoding="utf-8"))
    api_key = os.environ["FIREWORKS_API_KEY"]
    fw = FireworksClient(api_key=api_key)
    session = result["training_session"]
    snapshot = result["final_sampler_snapshot"].split("/")[-1]
    ckpts = fw.list_training_session_checkpoints(session)
    ckpt = next(c for c in ckpts if c["name"].endswith(snapshot))
    promoted = fw.promote_session_checkpoint(
        name=ckpt["name"],
        output_model_id=output_model_id,
        base_model=base_model,
    )
    print(f"Promoted checkpoint {ckpt['name']} -> {output_model_id}")
    print(json.dumps(promoted, indent=2, default=str))


def cleanup_session_from_result(result_path: Path) -> None:
    from fireworks.training.sdk import FireworksClient

    result = json.loads(result_path.read_text(encoding="utf-8"))
    session = result["training_session"]
    FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"]).delete_training_session(session)
    print(f"Deleted training session: {session}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--base-model", default="accounts/fireworks/models/glm-5p3-flash")
    p.add_argument("--tokenizer-model", default="zai-org/GLM-5.3-Flash")
    p.add_argument(
        "--effort-mode",
        choices=("all", "low", "high", "max"),
        default="all",
        help="'all' jointly trains all 3 native modes (low/high/max) using each row's effort tag.",
    )
    p.add_argument("--dataset", default="data/all_in_one_rl.jsonl")
    p.add_argument("--eval-rows", type=int, default=48)
    p.add_argument("--row-skip", type=int, default=0, help="Skip N leading training rows (e.g. 320 for Stage 1B unseen slice).")
    p.add_argument("--max-rows", type=int, default=360)
    p.add_argument("--budget-profile", choices=("standard", "annealed"), default="standard")
    p.add_argument("--init-from-checkpoint", default=None, help="Resumable DCP checkpoint path to continue from.")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--prompt-groups-per-step", type=int, default=16)
    p.add_argument("--completions-per-prompt", type=int, default=4)
    p.add_argument("--max-completion-tokens", type=int, default=6144)
    p.add_argument("--max-seq-len", type=int, default=16384)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--learning-rate", type=float, default=1.5e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--eps-clip", type=float, default=0.2)
    p.add_argument("--eps-clip-high", type=float, default=0.28)
    p.add_argument("--evaluation-interval", type=int, default=2)
    p.add_argument("--dcp-save-interval", type=int, default=5)
    p.add_argument("--max-concurrency-rollout-sample", type=int, default=16)
    p.add_argument("--training-tier", default=os.environ.get("FIREWORKS_TRAINING_TIER", "free"))
    p.add_argument("--snapshot-prefix", default="glm53-tl")
    p.add_argument("--run-dir", default=f"runs/glm53_thinkless_{int(time.time())}")
    p.add_argument("--preflight-only", action="store_true", help="Run Step-0 baseline eval only ($0 on free tier).")
    p.add_argument("--promote-model-id", default=None, help="Promote final checkpoint from --result-file.")
    p.add_argument("--cleanup-session", action="store_true", help="Delete training session in --result-file.")
    p.add_argument("--result-file", type=Path, default=None)
    p.add_argument("--wandb-project", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)

    if not os.environ.get("FIREWORKS_API_KEY"):
        print(
            "ERROR: FIREWORKS_API_KEY is not set.\n"
            "Copy .env.example to .env and paste your key (or set $env:FIREWORKS_API_KEY), then re-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.promote_model_id:
        if not args.result_file:
            raise ValueError("--result-file is required with --promote-model-id")
        promote_from_result(args.result_file, args.promote_model_id, args.base_model)
        return

    if args.cleanup_session:
        if not args.result_file:
            raise ValueError("--result-file is required with --cleanup-session")
        cleanup_session_from_result(args.result_file)
        return

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.dataset).open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    held_out = rows[: args.eval_rows]
    train_start = args.eval_rows + args.row_skip
    train_rows = rows[train_start : train_start + args.max_rows]
    if not train_rows and not args.preflight_only:
        raise ValueError(f"No training rows remaining after eval={args.eval_rows}, skip={args.row_skip} in {args.dataset}")

    cfg = Config(
        base_model=args.base_model,
        tokenizer_model=args.tokenizer_model,
        dataset=args.dataset,
        learning_rate=args.learning_rate,
        completions_per_prompt=args.completions_per_prompt,
        prompt_groups_per_step=args.prompt_groups_per_step,
        max_completion_tokens=args.max_completion_tokens,
        max_seq_len=args.max_seq_len,
        temperature=args.temperature,
        epochs=args.epochs,
        shuffle=False,
        max_rows=len(train_rows) if train_rows else 1,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        weight_decay=0.01,
        eps_clip=args.eps_clip,
        eps_clip_high=args.eps_clip_high,
        max_concurrency_rollout_sample=args.max_concurrency_rollout_sample,
        min_group_size=2,
        snapshot_prefix=args.snapshot_prefix,
        log_path=str(run_dir),
        metrics_file=str(run_dir / "metrics.jsonl"),
        init_from_checkpoint=args.init_from_checkpoint,
        resolved_rows_offset=0 if args.init_from_checkpoint else None,
        dcp_save_interval=args.dcp_save_interval,
        training_tier=args.training_tier,
        wandb=WandBConfig(project=args.wandb_project),
    )

    rollout_factory = functools.partial(
        make_all_in_one_rollout_fn,
        effort_mode=args.effort_mode,
        budget_profile=args.budget_profile,
    )
    eval_fn = make_heldout_evaluation(
        held_out,
        samples_per_row=1 if args.preflight_only else 2,
        metrics_fn=all_in_one_eval_metrics,
        max_concurrency=args.max_concurrency_rollout_sample,
    )

    if args.preflight_only:
        print(f"Running $0 Serverless Preflight Baseline ({len(held_out)} held-out rows) -> {run_dir}")
        result = run_sampling_preflight(cfg, rollout_fn_factory=rollout_factory, evaluation_fn=eval_fn)
        (run_dir / "preflight_baseline.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return

    with TerminalProgress(
        accuracy_metric="eval/accuracy",
        run_dir=run_dir,
        title=f"GLM-5.3-Flash Think-Less RL · {run_dir.name}",
    ) as progress:
        progress.evaluation_samples = len(held_out) * 2
        progress("run_started", method="rl", base_model=cfg.base_model, run_id=run_dir.name)
        try:
            result = async_rl_loop_serverless.main(
                cfg,
                rollout_fn_factory=rollout_factory,
                advantage_fn=mean_only_advantages,
                dynamic_filter_fn=has_reward_variance,
                evaluation_fn=eval_fn,
                evaluation_interval=args.evaluation_interval,
                rows=train_rows,
                progress_fn=progress,
            )
        except BaseException as exc:
            progress_stop(progress, exc)
            raise

    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    progress.print_summary(result, run_dir=run_dir)


if __name__ == "__main__":
    main()
