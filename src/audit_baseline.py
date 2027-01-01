#!/usr/bin/env python3
"""Phase 0 Pareto Baseline Audit across reasoning_effort = low | high | max.

Measures stock GLM-5.3-Flash (or a promoted Fireworks LoRA) across our stratified
all-in-one held-out split to map Accuracy vs. Thinking Tokens vs. OAA AUC.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src.rewards import GradeResult, compute_oaa_auc, evaluate_completion


async def query_one(
    client: httpx.AsyncClient,
    *,
    model: str,
    row: dict[str, Any],
    effort: str,
    max_tokens: int,
    sem: asyncio.Semaphore,
) -> tuple[GradeResult, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": row["messages"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": effort,
    }
    async with sem:
        resp = await client.post("https://api.fireworks.ai/inference/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()

    choice = data["choices"][0]
    msg = choice["message"]
    finish_reason = choice.get("finish_reason", "stop")
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    raw_text = f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content

    grade = await asyncio.to_thread(
        evaluate_completion,
        raw_text=raw_text,
        row=row,
        parsed_message=msg,
        finish_reason=finish_reason,
    )
    usage = data.get("usage", {})
    return grade, {
        "source": row.get("source"),
        "domain": grade.domain,
        "difficulty": grade.difficulty,
        "correct": grade.correct,
        "reward": grade.reward,
        "think_tokens": grade.think_tokens,
        "answer_tokens": grade.answer_tokens,
        "completion_tokens_api": usage.get("completion_tokens", grade.total_tokens),
        "truncated": grade.truncated,
    }


async def run_effort(
    *,
    api_key: str,
    model: str,
    rows: list[dict[str, Any]],
    effort: str,
    max_tokens: int,
    concurrency: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(headers=headers, timeout=300.0) as client:
        tasks = [
            query_one(client, model=model, row=r, effort=effort, max_tokens=max_tokens, sem=sem)
            for r in rows
        ]
        pairs = await asyncio.gather(*tasks)

    grades = [p[0] for p in pairs]
    records = [p[1] for p in pairs]
    n = len(grades)
    acc = sum(g.correct for g in grades) / n
    mean_think = sum(g.think_tokens for g in grades) / n
    mean_total = sum(r["completion_tokens_api"] for r in records) / n
    by_dom: dict[str, list[GradeResult]] = defaultdict(list)
    for g in grades:
        by_dom[g.domain].append(g)

    return {
        "effort": effort,
        "n": n,
        "accuracy": acc,
        "mean_think_tokens": mean_think,
        "mean_total_tokens": mean_total,
        "accuracy_per_1k_tokens": (acc * 1000.0) / max(1.0, mean_total),
        "oaa_auc": compute_oaa_auc(grades),
        "truncation_rate": sum(1.0 for g in grades if g.truncated) / n,
        "per_domain_acc": {d: sum(g.correct for g in gs) / len(gs) for d, gs in by_dom.items()},
        "per_domain_think": {d: sum(g.think_tokens for g in gs) / len(gs) for d, gs in by_dom.items()},
        "records": records,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/all_in_one_rl.jsonl"))
    parser.add_argument("--eval-rows", type=int, default=48)
    parser.add_argument("--model", default="accounts/fireworks/models/glm-5p3-flash")
    parser.add_argument("--efforts", nargs="+", default=["low", "high", "max"])
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/phase0_pareto_audit.json"))
    args = parser.parse_args()

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        print("ERROR: Set FIREWORKS_API_KEY in .env or environment first.", file=sys.stderr)
        sys.exit(1)

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()][: args.eval_rows]
    summary: dict[str, Any] = {"model": args.model, "eval_rows": len(rows), "efforts": {}}

    console = Console()
    table = Table(title=f"Phase 0 Pareto Audit · {args.model}")
    table.add_column("Effort")
    table.add_column("Acc", justify="right")
    table.add_column("Math", justify="right")
    table.add_column("Code", justify="right")
    table.add_column("General", justify="right")
    table.add_column("Trivial", justify="right")
    table.add_column("Avg Think", justify="right")
    table.add_column("Avg Total", justify="right")
    table.add_column("Acc/1k Tok", justify="right")
    table.add_column("OAA AUC", justify="right")

    for eff in args.efforts:
        console.print(f"[cyan]Auditing reasoning_effort={eff} ({len(rows)} rows)...[/cyan]")
        res = asyncio.run(
            run_effort(
                api_key=api_key,
                model=args.model,
                rows=rows,
                effort=eff,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
        )
        summary["efforts"][eff] = res
        pd = res["per_domain_acc"]
        table.add_row(
            eff,
            f"{res['accuracy']*100:.1f}%",
            f"{pd.get('math', 0)*100:.1f}%",
            f"{pd.get('code', 0)*100:.1f}%",
            f"{pd.get('general', 0)*100:.1f}%",
            f"{pd.get('trivial', 0)*100:.1f}%",
            f"{res['mean_think_tokens']:.0f}",
            f"{res['mean_total_tokens']:.0f}",
            f"{res['accuracy_per_1k_tokens']:.3f}",
            f"{res['oaa_auc']*100:.1f}%",
        )

    console.print(table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    console.print(f"[green]Saved audit report -> {args.out}[/green]")


if __name__ == "__main__":
    main()
