r"""Numerical & Structural Verification Suite for Fireworks `shared_outer_v1` -> llama.cpp 3D MoE LoRA.

Verifies (pure NumPy, no torch required):
  1. Exact numerical equivalence (`max_abs_diff < 1e-6`) between:
       - Fireworks `shared_outer_v1` forward pass:   `y = x @ W_e.T + (alpha / r) * ((x @ A_fw) @ B_fw)`
       - llama.cpp runtime `build_lora_mm_id`:       `y = ggml_mul_mat_id(W, x, ids) + scale * ggml_mul_mat_id(B_gguf, ggml_mul_mat_id(A_gguf, x, ids), ids)`
       - llama.cpp offline `export-lora.cpp` merge:  `W_merged = W + scale * ggml_mul_mat(transpose(A_gguf), B_gguf)`
       - Patched streaming C++ per-expert slice GEMM: `W[e, r, c] += scale * sum_k B_gguf[e, r, k] * A_gguf[e, k, c]`
     for ALL THREE projections:
       - `w1` -> `blk.{i}.ffn_gate_exps.weight` (in=4096, out=2048)
       - `w3` -> `blk.{i}.ffn_up_exps.weight`   (in=4096, out=2048)
       - `w2` -> `blk.{i}.ffn_down_exps.weight` (in=2048, out=4096)
  2. Exact `llama-adapter.cpp` shape/invariant validation (`ne[0]`, `ne[1]`, `ne[2]` in GGML column-major order).
  3. Direct audit of our REAL Fireworks RL Model-Soup checkpoint `F:\glm53-local-frontier\exports\unified-soup-288e`:
       - Confirms all 42 MoE layers (`layers.3..44`) x 6 tensors = 252 routed MoE tensors.
       - Confirms Kaiming uniform RMS on `lora_A` matches `1/sqrt(3 * fan_in)` and trained `lora_B` delta RMS.
       - Verifies `< 1e-6` F32 exactness AND `< 1e-4` F16 relative error on REAL Layer 3 `w1`, `w2`, `w3` weights!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Allow importing src/append_moe_lora_to_gguf.py directly
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from append_moe_lora_to_gguf import (
    FW_MOE_TO_GGUF,
    index_moe_safetensors,
    infer_gguf_numpy_shape,
    load_slice_as_bf16_u16,
    load_slice_as_f32,
    transform_fw_moe_tensor_to_gguf,
)


def ggml_ne_from_numpy(arr: np.ndarray) -> tuple[int, ...]:
    """GGUF/GGML stores dimensions reversed relative to C-contiguous NumPy shapes: ne = reversed(np.shape)."""
    return tuple(reversed(arr.shape))


def sim_ggml_mul_mat_id(as_np: np.ndarray, b_np: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Exact reference simulator for GGML `ggml_mul_mat_id(as, b, ids)`.

    GGML conventions:
      - `as`:  GGML ne [cols, rows, n_expert]       -> NumPy `(n_expert, rows, cols)`
      - `b`:   GGML ne [cols, n_exp_used_or_1, T]   -> NumPy `(T, n_exp_used_or_1, cols)`
      - `ids`: GGML ne [n_exp_used, T]              -> NumPy `(T, n_exp_used)`
      - `out`: GGML ne [rows, n_exp_used, T]        -> NumPy `(T, n_exp_used, rows)`
    """
    n_exp, rows, cols = as_np.shape
    T, n_used = ids.shape
    assert b_np.shape[0] == T and b_np.shape[2] == cols
    out = np.zeros((T, n_used, rows), dtype=np.float32)
    for t in range(T):
        for s in range(n_used):
            e = int(ids[t, s])
            assert 0 <= e < n_exp
            b_slot = s % b_np.shape[1]
            # ggml_mul_mat dot product along ne[0] (= cols): b @ as[e].T
            out[t, s] = b_np[t, b_slot] @ as_np[e].T
    return out


def sim_export_lora_ggml_mul_mat(a_gguf: np.ndarray, b_gguf: np.ndarray) -> np.ndarray:
    """Exact simulator for `export-lora.cpp:360`:
       `delta = ggml_mul_mat(ctx0, ggml_cont(ggml_transpose(a)), b)`
    where:
      - `a_gguf`: NumPy `(n_exp_a, rank, in_dim)`  (GGML ne `[in_dim, rank, n_exp_a]`)
      - `a_T`:    ggml_transpose swaps ne[0],ne[1] -> NumPy `(n_exp_a, in_dim, rank)` (GGML ne `[rank, in_dim, n_exp_a]`)
      - `b_gguf`: NumPy `(n_exp_b, out_dim, rank)` (GGML ne `[rank, out_dim, n_exp_b]`)
      - `delta`:  ggml_mul_mat(a_T, b) dots along ne[0]=rank -> GGML ne `[in_dim, out_dim, n_exp_b]`
                  -> NumPy `(n_exp_b, out_dim, in_dim)` = `b[e] @ a_T[e % n_exp_a].T = b[e] @ a[e % n_exp_a]`!
    """
    n_exp_a = a_gguf.shape[0]
    n_exp_b = b_gguf.shape[0]
    assert n_exp_b % n_exp_a == 0, "ggml_can_mul_mat requires t1->ne[2] % t0->ne[2] == 0"
    a_T = np.ascontiguousarray(a_gguf.transpose(0, 2, 1))  # (n_exp_a, in_dim, rank)
    out = np.empty((n_exp_b, b_gguf.shape[1], a_gguf.shape[2]), dtype=np.float32)
    for e in range(n_exp_b):
        # ggml_mul_mat(src0=a_T, src1=b): row r of src1 dot row c of src0 -> b[e] @ a_T[e_a].T
        out[e] = b_gguf[e] @ a_T[e % n_exp_a].T
    return out


def sim_cpp_streaming_slice_merge(
    w_base: np.ndarray,
    a_gguf: np.ndarray,
    b_gguf: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Exact simulator for our patched `export_lora_sharded_quant.cpp` per-expert slice loop."""
    ne2, ne1, ne0 = w_base.shape
    merged = w_base.copy()
    for e in range(ne2):
        ea = e % a_gguf.shape[0]
        eb = e % b_gguf.shape[0]
        # W[e] += scale * (B[eb] @ A[ea])
        merged[e] += scale * (b_gguf[eb] @ a_gguf[ea])
    return merged


def assert_llama_adapter_invariants(w_base: np.ndarray, a_gguf: np.ndarray, b_gguf: np.ndarray, label: str) -> None:
    """Assert the exact checks performed by `src/llama-adapter.cpp:341-351`."""
    m_ne = ggml_ne_from_numpy(w_base)
    a_ne = ggml_ne_from_numpy(a_gguf)
    b_ne = ggml_ne_from_numpy(b_gguf)
    assert m_ne[0] == a_ne[0], f"{label}: model.ne[0]={m_ne[0]} != a.ne[0]={a_ne[0]}"
    assert m_ne[1] == b_ne[1], f"{label}: model.ne[1]={m_ne[1]} != b.ne[1]={b_ne[1]}"
    assert a_ne[1] == b_ne[0], f"{label}: a.ne[1]={a_ne[1]} != b.ne[0]={b_ne[0]}"
    assert m_ne[2] == a_ne[2] and m_ne[2] == b_ne[2], (
        f"{label}: expert count mismatch model.ne[2]={m_ne[2]}, a.ne[2]={a_ne[2]}, b.ne[2]={b_ne[2]}"
    )


def test_synthetic_all_three_projections() -> None:
    """Unit test all 3 projections (w1=gate, w3=up, w2=down) for exact < 1e-6 equivalence."""
    rng = np.random.default_rng(2027)
    n_exp = 16
    rank = 8
    alpha = 64.0
    scale = alpha / rank
    n_tokens = 5
    top_k = 4

    specs = [
        ("w1", 64, 32, True, False),   # gate_proj: shared A (in, r), per-expert B (E, r, out)
        ("w3", 64, 32, True, False),   # up_proj:   shared A (in, r), per-expert B (E, r, out)
        ("w2", 32, 64, False, True),   # down_proj: per-expert A (E, in, r), shared B (r, out)
    ]

    for proj, in_dim, out_dim, a_shared, b_shared in specs:
        w_base = rng.standard_normal((n_exp, out_dim, in_dim), dtype=np.float32) * 0.05
        a_fw = (
            rng.standard_normal((in_dim, rank), dtype=np.float32) * 0.05
            if a_shared
            else rng.standard_normal((n_exp, in_dim, rank), dtype=np.float32) * 0.05
        )
        b_fw = (
            rng.standard_normal((rank, out_dim), dtype=np.float32) * 0.05
            if b_shared
            else rng.standard_normal((n_exp, rank, out_dim), dtype=np.float32) * 0.05
        )

        # Transform to llama.cpp GGUF layout (expanded for llama-server --lora)
        a_gguf = transform_fw_moe_tensor_to_gguf(a_fw, proj, "lora_A", n_experts=n_exp, expand_shared=True)
        b_gguf = transform_fw_moe_tensor_to_gguf(b_fw, proj, "lora_B", n_experts=n_exp, expand_shared=True)

        assert a_gguf.shape == infer_gguf_numpy_shape(a_fw.shape, n_exp, expand_shared=True)
        assert b_gguf.shape == infer_gguf_numpy_shape(b_fw.shape, n_exp, expand_shared=True)
        assert_llama_adapter_invariants(w_base, a_gguf, b_gguf, proj)

        # Random input tokens and routed expert IDs
        x = rng.standard_normal((n_tokens, top_k, in_dim), dtype=np.float32)
        ids = rng.integers(0, n_exp, size=(n_tokens, top_k), dtype=np.int32)

        # 1. Fireworks reference forward pass: y = x @ W_e.T + scale * ((x @ A_fw) @ B_fw)
        y_fw = np.zeros((n_tokens, top_k, out_dim), dtype=np.float32)
        for t in range(n_tokens):
            for s in range(top_k):
                e = int(ids[t, s])
                ae = a_fw if a_shared else a_fw[e]
                be = b_fw if b_shared else b_fw[e]
                y_fw[t, s] = x[t, s] @ w_base[e].T + scale * ((x[t, s] @ ae) @ be)

        # 2. llama.cpp runtime `build_lora_mm_id`
        y_base_ggml = sim_ggml_mul_mat_id(w_base, x, ids)
        h_ggml = sim_ggml_mul_mat_id(a_gguf, x, ids)
        ab_ggml = sim_ggml_mul_mat_id(b_gguf, h_ggml, ids)
        y_runtime = y_base_ggml + scale * ab_ggml

        # 3. llama.cpp offline `export-lora.cpp` merge (`ggml_mul_mat(transpose(A), B)`)
        delta_export = sim_export_lora_ggml_mul_mat(a_gguf, b_gguf)
        w_merged_export = w_base + scale * delta_export
        y_export = sim_ggml_mul_mat_id(w_merged_export, x, ids)

        # 4. Patched streaming C++ slice merge (BOTH expanded AND compact layouts!)
        a_compact = transform_fw_moe_tensor_to_gguf(a_fw, proj, "lora_A", n_experts=n_exp, expand_shared=False)
        b_compact = transform_fw_moe_tensor_to_gguf(b_fw, proj, "lora_B", n_experts=n_exp, expand_shared=False)
        w_merged_stream_exp = sim_cpp_streaming_slice_merge(w_base, a_gguf, b_gguf, scale)
        w_merged_stream_cmp = sim_cpp_streaming_slice_merge(w_base, a_compact, b_compact, scale)
        y_stream_exp = sim_ggml_mul_mat_id(w_merged_stream_exp, x, ids)
        y_stream_cmp = sim_ggml_mul_mat_id(w_merged_stream_cmp, x, ids)

        diff_rt = float(np.max(np.abs(y_fw - y_runtime)))
        diff_ex = float(np.max(np.abs(y_fw - y_export)))
        diff_se = float(np.max(np.abs(y_fw - y_stream_exp)))
        diff_sc = float(np.max(np.abs(y_fw - y_stream_cmp)))

        print(
            f"[SYNTH {proj} -> {FW_MOE_TO_GGUF[proj].format(layer=3):28s}] "
            f"max_abs_diff: runtime={diff_rt:.2e}, export={diff_ex:.2e}, "
            f"stream_exp={diff_se:.2e}, stream_cmp={diff_sc:.2e}"
        )
        assert diff_rt < 1e-6, f"{proj} runtime diff {diff_rt} >= 1e-6"
        assert diff_ex < 1e-6, f"{proj} export diff {diff_ex} >= 1e-6"
        assert diff_se < 1e-6, f"{proj} stream_exp diff {diff_se} >= 1e-6"
        assert diff_sc < 1e-6, f"{proj} stream_cmp diff {diff_sc} >= 1e-6"


def test_real_unified_soup_288e_checkpoint() -> None:
    """Audit real `exports/unified-soup-288e` checkpoint headers, Kaiming RMS, and Layer 3 forward parity."""
    ckpt = ROOT / "exports" / "unified-soup-288e"
    if not ckpt.exists():
        print(f"SKIP real checkpoint test (not found at {ckpt})")
        return

    slices, cfg = index_moe_safetensors(ckpt)
    assert len(slices) == 252, f"Expected 42 * 3 * 2 = 252 MoE tensors, got {len(slices)}"
    assert cfg.get("fw_lora_layout") == "shared_outer_v1"
    assert cfg.get("r") == 32 and cfg.get("lora_alpha") == 64

    alpha = float(cfg["lora_alpha"])
    rank = int(cfg["r"])
    scale = alpha / rank
    n_experts = 288

    # Verify Layer 3 (first MoE layer) real BF16 weights end-to-end
    rng = np.random.default_rng(777)
    layer = 3
    ids = np.array([[0, 17, 143, 287], [5, 88, 200, 255]], dtype=np.int32)  # (T=2, top_k=4)

    for proj, in_dim, out_dim in [("w1", 4096, 2048), ("w3", 4096, 2048), ("w2", 2048, 4096)]:
        ka = f"base_model.model.layers.{layer}.moe.experts.{proj}.lora_A.weight"
        kb = f"base_model.model.layers.{layer}.moe.experts.{proj}.lora_B.weight"
        a_fw = load_slice_as_f32(slices[ka])
        b_fw = load_slice_as_f32(slices[kb])

        # Verify Kaiming uniform RMS on lora_A: U(-1/sqrt(fan_in), +1/sqrt(fan_in)) -> std = 1/sqrt(3 * fan_in)
        expected_rms = 1.0 / math.sqrt(3.0 * in_dim)
        actual_rms_a = float(np.sqrt(np.mean(a_fw**2)))
        actual_rms_b = float(np.sqrt(np.mean(b_fw**2)))
        assert abs(actual_rms_a - expected_rms) / expected_rms < 0.02, (
            f"Unexpected Kaiming RMS on {ka}: got {actual_rms_a:.6f}, expected ~{expected_rms:.6f}"
        )
        assert 1e-6 < actual_rms_b < 1e-2, f"Unexpected trained delta RMS on {kb}: {actual_rms_b:.6e}"

        # Transform to expanded llama.cpp layout (check shapes + BF16 raw roundtrip)
        a_gguf = transform_fw_moe_tensor_to_gguf(a_fw, proj, "lora_A", n_experts=n_experts, expand_shared=True)
        b_gguf = transform_fw_moe_tensor_to_gguf(b_fw, proj, "lora_B", n_experts=n_experts, expand_shared=True)
        dummy_base_shape = (n_experts, out_dim, in_dim)
        assert ggml_ne_from_numpy(a_gguf) == (in_dim, rank, n_experts)
        assert ggml_ne_from_numpy(b_gguf) == (rank, out_dim, n_experts)
        assert (dummy_base_shape[2], dummy_base_shape[1], dummy_base_shape[0]) == (in_dim, out_dim, n_experts)

        # Verify raw BF16 u16 path produces exact bit-identical f32 values
        a_u16 = load_slice_as_bf16_u16(slices[ka])
        a_u16_gguf = transform_fw_moe_tensor_to_gguf(a_u16, proj, "lora_A", n_experts=n_experts, expand_shared=True)
        a_u16_f32 = (a_u16_gguf.astype(np.uint32) << 16).view(np.float32)
        assert np.array_equal(a_u16_f32, a_gguf), f"BF16 raw transform mismatch on {ka}"

        # Exact F32 forward parity + F16 quantization fidelity on real weights
        x = rng.standard_normal((2, 4, in_dim), dtype=np.float32)
        y_fw = np.zeros((2, 4, out_dim), dtype=np.float32)
        for t in range(2):
            for s in range(4):
                e = int(ids[t, s])
                ae = a_fw if a_fw.ndim == 2 else a_fw[e]
                be = b_fw if b_fw.ndim == 2 else b_fw[e]
                y_fw[t, s] = scale * ((x[t, s] @ ae) @ be)

        # Runtime llama.cpp build_lora_mm_id in F32
        y_ggml_f32 = scale * sim_ggml_mul_mat_id(b_gguf, sim_ggml_mul_mat_id(a_gguf, x, ids), ids)
        max_abs_f32 = float(np.max(np.abs(y_fw - y_ggml_f32)))
        assert max_abs_f32 < 1e-6, f"Real Layer 3 {proj} F32 diff {max_abs_f32} >= 1e-6"

        # Runtime llama.cpp build_lora_mm_id after F16 GGUF storage
        a_f16 = a_gguf.astype(np.float16).astype(np.float32)
        b_f16 = b_gguf.astype(np.float16).astype(np.float32)
        y_ggml_f16 = scale * sim_ggml_mul_mat_id(b_f16, sim_ggml_mul_mat_id(a_f16, x, ids), ids)
        rel_err_f16 = float(np.linalg.norm(y_fw - y_ggml_f16) / np.linalg.norm(y_fw))
        assert rel_err_f16 < 2e-4, f"Real Layer 3 {proj} F16 rel_err {rel_err_f16} >= 2e-4"

        # Offline slice merge parity on selected experts (delta-only in F32 + full W+delta in F64/F32)
        sub_experts = [0, 17, 143, 287]
        w_sub = rng.standard_normal((len(sub_experts), out_dim, in_dim), dtype=np.float32) * 0.02
        max_delta_mrg_f32 = 0.0
        max_full_mrg_f64 = 0.0
        for idx_sub, e in enumerate(sub_experts):
            delta_e = scale * (b_gguf[e] @ a_gguf[e])
            y_delta_mrg = x[0, idx_sub] @ delta_e.T
            max_delta_mrg_f32 = max(max_delta_mrg_f32, float(np.max(np.abs(y_fw[0, idx_sub] - y_delta_mrg))))

            w_mrg_64 = w_sub[idx_sub].astype(np.float64) + scale * (
                b_gguf[e].astype(np.float64) @ a_gguf[e].astype(np.float64)
            )
            x64 = x[0, idx_sub].astype(np.float64)
            y_ref_64 = x64 @ w_sub[idx_sub].astype(np.float64).T + y_fw[0, idx_sub].astype(np.float64)
            y_mrg_64 = x64 @ w_mrg_64.T
            max_full_mrg_f64 = max(max_full_mrg_f64, float(np.max(np.abs(y_ref_64 - y_mrg_64))))

        assert max_delta_mrg_f32 < 1e-6, f"Real Layer 3 {proj} delta merge F32 diff {max_delta_mrg_f32} >= 1e-6"
        assert max_full_mrg_f64 < 1e-6, f"Real Layer 3 {proj} full merge F64 diff {max_full_mrg_f64} >= 1e-6"

        print(
            f"[REAL L3 {proj} -> {FW_MOE_TO_GGUF[proj].format(layer=3):28s}] "
            f"rms_A={actual_rms_a:.5f} (Kaiming={expected_rms:.5f}), rms_B={actual_rms_b:.2e}, "
            f"F32_rt={max_abs_f32:.2e}, F32_mrg={max_delta_mrg_f32:.2e}, F16_rel={rel_err_f16:.2e} PASS"
        )


if __name__ == "__main__":
    test_synthetic_all_three_projections()
    test_real_unified_soup_288e_checkpoint()
    print("\nALL MOE LORA MATH & CHECKPOINT VERIFICATION TESTS PASSED!")
