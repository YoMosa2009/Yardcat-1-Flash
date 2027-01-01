"""Sharded-Safe Trajectory Model-Soup LoRA Merger for GLM-5.3-Flash Think-Less RL.

Supports both sharded Fireworks PEFT LoRA exports (`adapter_model.safetensors.index.json`,
e.g. 8 shards ~5.5 GB) and single-file `adapter_model.safetensors` exports.

Streams shard-by-shard so peak RAM stays under ~2 GB on Windows laptops/PCs, and produces:
1. Full 288-expert unified LoRA (sharded cleanly, for Tier 1 unpruned GGUFs)
2. Pruned-safe attention + shared + dense MLP unified LoRA (single compact ~200-400 MB
   safetensors file stripping routed experts `moe.experts.w1/w2/w3`, for Tier 2 152E & Tier 3 72E!)
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


ROUTED_EXPERT_TOKENS = (".moe.experts.", ".w1.", ".w2.", ".w3.")


def find_adapter_root(adapter_dir: Path) -> Path:
    for pattern in ("adapter_model.safetensors.index.json", "adapter_model.safetensors"):
        hits = sorted(Path(p) for p in glob.glob(str(adapter_dir / "**" / pattern), recursive=True))
        if hits:
            return hits[0].parent
    raise FileNotFoundError(f"No adapter_model.safetensors(.index.json) found under {adapter_dir}")


def load_weight_map(root: Path) -> dict[str, str]:
    idx = root / "adapter_model.safetensors.index.json"
    if idx.exists():
        data = json.loads(idx.read_text(encoding="utf-8"))
        return dict(data["weight_map"])
    single = root / "adapter_model.safetensors"
    if single.exists():
        t = load_file(str(single))
        return {k: "adapter_model.safetensors" for k in t}
    raise FileNotFoundError(f"No safetensors index or file in {root}")


def is_routed_expert_tensor(key: str) -> bool:
    return any(tok in key for tok in ROUTED_EXPERT_TOKENS)


def merge_adapters(primary_dir: Path, secondary_dir: Path, out_full: Path, out_pruned: Path, alpha: float) -> None:
    p_root = find_adapter_root(primary_dir)
    s_root = find_adapter_root(secondary_dir)
    print(f"Primary root   : {p_root}")
    print(f"Secondary root : {s_root}")

    p_map = load_weight_map(p_root)
    s_map = load_weight_map(s_root)

    # Group primary keys by shard file so we stream shard-by-shard with low peak RAM
    by_p_shard: dict[str, list[str]] = defaultdict(list)
    for k, shard in p_map.items():
        by_p_shard[shard].append(k)

    out_full.mkdir(parents=True, exist_ok=True)
    out_pruned.mkdir(parents=True, exist_ok=True)

    pruned_tensors: dict[str, torch.Tensor] = {}
    full_weight_map: dict[str, str] = {}
    total_matched = 0
    total_tensors = 0
    l2_sum = 0.0

    # Cache at most one secondary shard at a time
    s_cache_name: str | None = None
    s_cache: dict[str, torch.Tensor] = {}

    for shard_name in sorted(by_p_shard.keys()):
        print(f"Processing shard {shard_name} ({len(by_p_shard[shard_name])} tensors)...")
        p_tensors = load_file(str(p_root / shard_name))
        out_shard_tensors: dict[str, torch.Tensor] = {}

        for k in by_p_shard[shard_name]:
            v1 = p_tensors[k]
            total_tensors += 1
            if k in s_map:
                s_shard = s_map[k]
                if s_shard != s_cache_name:
                    s_cache = load_file(str(s_root / s_shard))
                    s_cache_name = s_shard
                v2 = s_cache[k]
                if v2.shape == v1.shape:
                    f1 = v1.float()
                    f2 = v2.float()
                    blend = (alpha * f1 + (1.0 - alpha) * f2).to(v1.dtype)
                    out_shard_tensors[k] = blend
                    total_matched += 1
                    l2_sum += torch.norm(f1 - f2).item()
                else:
                    out_shard_tensors[k] = v1
            else:
                out_shard_tensors[k] = v1

            full_weight_map[k] = shard_name
            if not is_routed_expert_tensor(k):
                # Normalize Fireworks' double prefix so llama.cpp convert_lora_to_gguf.py
                # maps every layer cleanly via Glm5NextModel (`model.layers.{bid}.*`)
                norm_k = k.replace("base_model.model.model.language_model.", "base_model.model.model.")
                pruned_tensors[norm_k] = out_shard_tensors[k]

        save_file(out_shard_tensors, str(out_full / shard_name))

    # Write full sharded index + metadata files
    if len(by_p_shard) > 1:
        (out_full / "adapter_model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"format": "pt"}, "weight_map": full_weight_map}, indent=2) + "\n",
            encoding="utf-8",
        )
    # Write adapter_config.json (Fireworks exports omit it; verified r=32, alpha=64 from RL config + Kaiming RMS)
    default_full_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "zai-org/GLM-5.3-Flash",
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": [
            "b_proj", "down_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj",
            "gate_proj", "k_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj",
            "q_a_proj", "q_b_proj", "q_proj", "up_proj", "v_proj", "w1", "w2", "w3",
        ],
    }
    cfg_src = p_root / "adapter_config.json"
    base_cfg = json.loads(cfg_src.read_text(encoding="utf-8")) if cfg_src.exists() else default_full_cfg
    (out_full / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")
    for fname in ("generation_config.json", "tokenizer_config.json"):
        src = p_root / fname
        if src.exists():
            shutil.copy2(src, out_full / fname)

    # Write pruned-safe single-file adapter (attention + shared + dense MLP only — 100% llama.cpp native!)
    save_file(pruned_tensors, str(out_pruned / "adapter_model.safetensors"))
    pruned_cfg = dict(base_cfg)
    if isinstance(pruned_cfg.get("target_modules"), list):
        pruned_cfg["target_modules"] = [m for m in pruned_cfg["target_modules"] if m not in ("w1", "w2", "w3")]
    (out_pruned / "adapter_config.json").write_text(json.dumps(pruned_cfg, indent=2) + "\n", encoding="utf-8")
    for fname in ("generation_config.json", "tokenizer_config.json"):
        src = p_root / fname
        if src.exists():
            shutil.copy2(src, out_pruned / fname)

    pruned_mb = (out_pruned / "adapter_model.safetensors").stat().st_size / 1e6
    print(f"\n=== Model-Soup Merge Complete (alpha={alpha:.2f}) ===")
    print(f"Matched & merged tensors : {total_matched}/{total_tensors} (mean L2 delta={l2_sum / max(total_matched, 1):.5f})")
    print(f"Full 288E unified LoRA   : {out_full} ({len(by_p_shard)} shards)")
    print(f"Pruned-safe unified LoRA : {out_pruned} ({len(pruned_tensors)} tensors, {pruned_mb:.1f} MB single file!)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--secondary", type=Path, required=True)
    p.add_argument("--out-full", type=Path, required=True)
    p.add_argument("--out-pruned", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=0.65)
    args = p.parse_args()
    merge_adapters(args.primary, args.secondary, args.out_full, args.out_pruned, args.alpha)


if __name__ == "__main__":
    main()
