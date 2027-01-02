#!/usr/bin/env python3
"""Empirical Tensor & Subspace Audit of YardCat-1-Flash RL LoRA Checkpoints (v3-frontier vs v4-s6).

Zero-retraining mathematical weight-arithmetic analysis on the actual 45-layer GLM-5.3-Flash
PEFT safetensors exports (`v3-frontier` Step 16 vs `v4-s6` Annealed Step 6 vs `unified-soup`).

Uses exact rank-r Gram-trace identities:
    <B1 A1, B2 A2>_F = Tr((B1^T B2) (A2 A1^T))
and QR-SVD rank-r projection:
    B_cat = Q_B R_B,  A_cat = R_A Q_A  =>  SVD(R_B R_A)  (only 2r x 2r = 64 x 64!)
so all 1,000+ 4096-dim projections + sampled 288-expert 3D tensors are audited to machine
precision in seconds with < 300 MB RAM.
"""

from __future__ import annotations

import glob
import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

DSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43}
DENSE_LAYERS = {0, 1, 2}


def find_root(base: Path) -> Path:
    hits = sorted(Path(p) for p in glob.glob(str(base / "**" / "adapter_model.safetensors.index.json"), recursive=True))
    if hits:
        return hits[0].parent
    hits = sorted(Path(p) for p in glob.glob(str(base / "**" / "adapter_model.safetensors"), recursive=True))
    if hits:
        return hits[0].parent
    raise FileNotFoundError(f"Cannot find safetensors under {base}")


class SafetensorReader:
    def __init__(self, root: Path) -> None:
        self.root = root
        idx_file = root / "adapter_model.safetensors.index.json"
        if idx_file.exists():
            wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            shards = sorted(set(wmap.values()))
        else:
            shards = ["adapter_model.safetensors"]
        self.headers: dict[str, tuple[Path, int, dict[str, Any]]] = {}
        self.key_to_shard: dict[str, str] = {}
        for sh in shards:
            p = root / sh
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self.headers[sh] = (p, hlen, hdr)
            for k in hdr:
                if k != "__metadata__":
                    self.key_to_shard[k] = sh

    def keys(self) -> list[str]:
        return sorted(self.key_to_shard.keys())

    def load_f32(self, key: str) -> np.ndarray:
        sh = self.key_to_shard[key]
        p, hlen, hdr = self.headers[sh]
        meta = hdr[key]
        s, e = meta["data_offsets"]
        dtype = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        with open(p, "rb") as f:
            f.seek(8 + hlen + s)
            raw = f.read(e - s)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
        raise ValueError(f"Unsupported dtype {dtype}")


def frob_inner_2d(B1: np.ndarray, A1: np.ndarray, B2: np.ndarray, A2: np.ndarray) -> float:
    """Compute <B1 @ A1, B2 @ A2>_F where B_i is (d_out, r) and A_i is (r, d_in)."""
    G_B = B1.T @ B2  # (r, r)
    G_A = A2 @ A1.T  # (r, r)
    return float(np.sum(G_B * G_A.T))


def exact_svd_rank_r_error(
    B1: np.ndarray, A1: np.ndarray, B2: np.ndarray, A2: np.ndarray, lam: float, r: int = 32
) -> tuple[float, float, float]:
    """Compute ||W_true||_F, ||W_true - W_svd_r||_F / ||W_true||_F, and stable rank of W_true.

    W_true = lam * (B1 @ A1) + (1 - lam) * (B2 @ A2) = [lam*B1, (1-lam)*B2] @ [A1; A2]
    """
    B_cat = np.concatenate([lam * B1, (1.0 - lam) * B2], axis=1)  # (d_out, 2r)
    A_cat = np.concatenate([A1, A2], axis=0)                      # (2r, d_in)
    _, R_B = np.linalg.qr(B_cat, mode="reduced")                  # (2r, 2r)
    _, R_AT = np.linalg.qr(A_cat.T, mode="reduced")               # (2r, 2r)
    core = R_B @ R_AT.T                                           # (2r, 2r)
    s = np.linalg.svd(core, compute_uv=False)
    total_sq = float(np.sum(s ** 2))
    if total_sq <= 1e-20:
        return 0.0, 0.0, 0.0
    tail_sq = float(np.sum(s[r:] ** 2))
    stable_rank = total_sq / float(s[0] ** 2)
    return math.sqrt(total_sq), math.sqrt(max(0.0, tail_sq) / total_sq), stable_rank


def classify_module(base_key: str) -> tuple[int, str, str]:
    m = re.search(r"layers\.(\d+)\.(.+)$", base_key)
    if not m:
        return -1, "other", "other"
    layer = int(m.group(1))
    rest = m.group(2)
    ltype = "dense_stem" if layer in DENSE_LAYERS else ("dsa_full_attn" if layer in DSA_LAYERS else "kda_linear_attn")
    if "moe.experts." in rest:
        mcat = "routed_experts"
    elif "shared_experts" in rest:
        mcat = "shared_experts"
    elif "mlp." in rest:
        mcat = "dense_mlp"
    elif any(x in rest for x in ("kv_a_proj", "kv_b_proj", "q_a_proj", "q_b_proj")):
        mcat = "dsa_mla_kv_q"
    elif any(x in rest for x in ("f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "b_proj")):
        mcat = "kda_gates_delta"
    elif any(x in rest for x in ("q_proj", "k_proj", "v_proj", "o_proj")):
        mcat = "dsa_o_proj" if layer in DSA_LAYERS else "kda_qkvo"
    else:
        mcat = rest
    return layer, ltype, mcat


def normalize_2d_factors(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical (B, A) such that delta_W = B @ A with B:(d_out, r), A:(r, d_in)."""
    # Standard PEFT 2D: lora_A is (r, d_in) or (d_in, r); lora_B is (d_out, r) or (r, d_out)
    if A.shape[0] <= 64 and B.shape[1] <= 64 and A.shape[0] == B.shape[1]:
        return B, A
    if A.shape[1] <= 64 and B.shape[0] <= 64 and A.shape[1] == B.shape[0]:
        return B.T, A.T
    raise ValueError(f"Cannot align 2D LoRA shapes A={A.shape}, B={B.shape}")


def main() -> None:
    repo = Path(r"F:\glm53-local-frontier")
    v3_root = find_root(repo / "exports" / "glm53-flash-thinkless-v3-frontier")
    v4_root = find_root(repo / "exports" / "glm53-flash-thinkless-v4-s6")

    r3 = SafetensorReader(v3_root)
    r4 = SafetensorReader(v4_root)

    scale = 64.0 / 32.0  # alpha / r = 2.0
    lam = 0.65           # v4 weight in current 0.65*v4 + 0.35*v3 soup

    a_keys = [k for k in r4.keys() if ".lora_A." in k and k in r3.key_to_shard]
    by_cat: dict[str, list[dict[str, float]]] = defaultdict(list)
    by_layer: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for ak in a_keys:
        bk = ak.replace(".lora_A.", ".lora_B.")
        if bk not in r4.key_to_shard or bk not in r3.key_to_shard:
            continue
        base_key = ak.replace(".lora_A.weight", "")
        layer, ltype, mcat = classify_module(base_key)

        A4, B4 = r4.load_f32(ak), r4.load_f32(bk)
        A3, B3 = r3.load_f32(ak), r3.load_f32(bk)

        if mcat == "routed_experts":
            # Sample 16 evenly spaced experts out of 288 for fast exact 3D audit
            if layer not in (3, 5, 7, 15, 22, 23, 31, 38, 43, 44):
                continue
            sample_e = np.linspace(0, 287, 16, dtype=int)
            norms3, norms4, cos_list, rel_err_list, shrink_list, svd_err_list, srank_list = [], [], [], [], [], [], []
            for e in sample_e:
                # Fireworks shared_outer_v1: A is (d_in, r) or (288, d_in, r), B is (288, r, d_out) or (r, d_out)
                a4_e = A4[e].T if A4.ndim == 3 else A4.T  # (r, d_in)
                b4_e = B4[e].T if B4.ndim == 3 else B4.T  # (d_out, r)
                a3_e = A3[e].T if A3.ndim == 3 else A3.T
                b3_e = B3[e].T if B3.ndim == 3 else B3.T

                n4_sq = frob_inner_2d(b4_e, a4_e, b4_e, a4_e)
                n3_sq = frob_inner_2d(b3_e, a3_e, b3_e, a3_e)
                c34 = frob_inner_2d(b4_e, a4_e, b3_e, a3_e)
                cos = c34 / max(math.sqrt(n4_sq * n3_sq), 1e-20)

                b_fac = lam * b4_e + (1.0 - lam) * b3_e
                a_fac = lam * a4_e + (1.0 - lam) * a3_e
                n_fac_sq = frob_inner_2d(b_fac, a_fac, b_fac, a_fac)
                n_true_sq = (lam ** 2) * n4_sq + ((1.0 - lam) ** 2) * n3_sq + 2.0 * lam * (1.0 - lam) * c34
                cross_true_fac = lam * frob_inner_2d(b4_e, a4_e, b_fac, a_fac) + (1.0 - lam) * frob_inner_2d(b3_e, a3_e, b_fac, a_fac)
                diff_sq = max(0.0, n_true_sq + n_fac_sq - 2.0 * cross_true_fac)

                _, svd_rel_err, srank = exact_svd_rank_r_error(b4_e, a4_e, b3_e, a3_e, lam, r=32)
                norms4.append(scale * math.sqrt(max(0.0, n4_sq)))
                norms3.append(scale * math.sqrt(max(0.0, n3_sq)))
                cos_list.append(cos)
                rel_err_list.append(math.sqrt(diff_sq / max(n_true_sq, 1e-20)))
                shrink_list.append(math.sqrt(max(0.0, n_fac_sq) / max(n_true_sq, 1e-20)))
                svd_err_list.append(svd_rel_err)
                srank_list.append(srank)

            rec = {
                "norm_v3": float(np.mean(norms3)),
                "norm_v4": float(np.mean(norms4)),
                "cos_v3_v4": float(np.mean(cos_list)),
                "factor_blend_rel_err": float(np.mean(rel_err_list)),
                "factor_norm_ratio": float(np.mean(shrink_list)),
                "svd32_rel_err": float(np.mean(svd_err_list)),
                "stable_rank": float(np.mean(srank_list)),
            }
            by_cat[f"{ltype}:{mcat}"].append(rec)
            continue

        b4, a4 = normalize_2d_factors(A4, B4)
        b3, a3 = normalize_2d_factors(A3, B3)

        n4_sq = frob_inner_2d(b4, a4, b4, a4)
        n3_sq = frob_inner_2d(b3, a3, b3, a3)
        c34 = frob_inner_2d(b4, a4, b3, a3)
        cos = c34 / max(math.sqrt(n4_sq * n3_sq), 1e-20)

        # Drift ||W4 - W3||_F
        drift_sq = max(0.0, n4_sq + n3_sq - 2.0 * c34)

        # Factor-wise blend vs True Function-Space Linear Soup
        b_fac = lam * b4 + (1.0 - lam) * b3
        a_fac = lam * a4 + (1.0 - lam) * a3
        n_fac_sq = frob_inner_2d(b_fac, a_fac, b_fac, a_fac)
        n_true_sq = (lam ** 2) * n4_sq + ((1.0 - lam) ** 2) * n3_sq + 2.0 * lam * (1.0 - lam) * c34
        cross_true_fac = lam * frob_inner_2d(b4, a4, b_fac, a_fac) + (1.0 - lam) * frob_inner_2d(b3, a3, b_fac, a_fac)
        diff_sq = max(0.0, n_true_sq + n_fac_sq - 2.0 * cross_true_fac)

        _, svd_rel_err, srank = exact_svd_rank_r_error(b4, a4, b3, a3, lam, r=32)

        rec = {
            "norm_v3": scale * math.sqrt(max(0.0, n3_sq)),
            "norm_v4": scale * math.sqrt(max(0.0, n4_sq)),
            "drift_v4_v3": scale * math.sqrt(drift_sq),
            "cos_v3_v4": cos,
            "factor_blend_rel_err": math.sqrt(diff_sq / max(n_true_sq, 1e-20)),
            "factor_norm_ratio": math.sqrt(max(0.0, n_fac_sq) / max(n_true_sq, 1e-20)),
            "svd32_rel_err": svd_rel_err,
            "stable_rank": srank,
        }
        by_cat[f"{ltype}:{mcat}"].append(rec)
        by_layer[layer]["norm_v3_sq"] += (scale ** 2) * max(0.0, n3_sq)
        by_layer[layer]["norm_v4_sq"] += (scale ** 2) * max(0.0, n4_sq)
        by_layer[layer]["drift_sq"] += (scale ** 2) * drift_sq
        by_layer[layer]["count"] += 1

    summary_cats = {}
    for cat, items in sorted(by_cat.items()):
        summary_cats[cat] = {
            "count": len(items),
            "mean_norm_v3": round(float(np.mean([x["norm_v3"] for x in items])), 5),
            "mean_norm_v4": round(float(np.mean([x["norm_v4"] for x in items])), 5),
            "v4_over_v3_ratio": round(
                float(np.mean([x["norm_v4"] for x in items]) / max(np.mean([x["norm_v3"] for x in items]), 1e-12)), 4
            ),
            "mean_cos_v3_v4": round(float(np.mean([x["cos_v3_v4"] for x in items])), 5),
            "mean_factor_blend_rel_err_pct": round(100.0 * float(np.mean([x["factor_blend_rel_err"] for x in items])), 3),
            "mean_factor_norm_ratio": round(float(np.mean([x["factor_norm_ratio"] for x in items])), 5),
            "mean_svd32_rel_err_pct": round(100.0 * float(np.mean([x["svd32_rel_err"] for x in items])), 3),
            "mean_stable_rank": round(float(np.mean([x["stable_rank"] for x in items])), 2),
        }

    layer_table = []
    for l in sorted(by_layer.keys()):
        d = by_layer[l]
        n3 = math.sqrt(d["norm_v3_sq"])
        n4 = math.sqrt(d["norm_v4_sq"])
        dr = math.sqrt(d["drift_sq"])
        layer_table.append({
            "layer": l,
            "type": "DENSE_KDA" if l in DENSE_LAYERS else ("MOE_DSA_FULL" if l in DSA_LAYERS else "MOE_KDA_LIN"),
            "brainstem_norm_v3": round(n3, 4),
            "brainstem_norm_v4": round(n4, 4),
            "drift_v4_minus_v3": round(dr, 4),
            "rel_drift_pct": round(100.0 * dr / max(n3, 1e-12), 2),
        })

    out = {
        "by_category": summary_cats,
        "by_layer": layer_table,
    }
    out_path = repo / "research_carbon" / "lora_subspace_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_cats, indent=2))
    print("\nTop-10 Highest-Drift Brainstem Layers (v3-frontier -> v4-s6):")
    for row in sorted(layer_table, key=lambda x: x["drift_v4_minus_v3"], reverse=True)[:10]:
        print(" ", row)


if __name__ == "__main__":
    main()
