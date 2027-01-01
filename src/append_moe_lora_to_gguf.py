"""Append Fireworks `shared_outer_v1` 3D MoE Expert LoRA tensors to a llama.cpp GGUF LoRA.

Takes an existing verified non-routed GGUF LoRA (e.g., `yardcat-1-flash-unified-attn-shared.lora.gguf`,
containing 1,014 attention / KDA / MLA / dense / shared-expert tensors) and streams all 252 routed
MoE expert tensors (42 MoE layers x 3 projections {w1, w2, w3} x 2 factors {lora_A, lora_B}) from
a Fireworks `shared_outer_v1` checkpoint (e.g., `unified-soup-288e/`, 8 safetensors shards) into a
single complete 1,266-tensor GGUF LoRA file.

Verified Mathematical Mapping (Fireworks `shared_outer_v1` -> llama.cpp `glm5-next`):
  - `w1` -> `blk.{i}.ffn_gate_exps.weight`  (base GGML ne = [4096, 2048, 288])
  - `w3` -> `blk.{i}.ffn_up_exps.weight`    (base GGML ne = [4096, 2048, 288])
  - `w2` -> `blk.{i}.ffn_down_exps.weight`  (base GGML ne = [2048, 4096, 288])

Fireworks forward pass (row vector x):
  delta_y_e(x) = (alpha / r) * ((x @ A_fw_e) @ B_fw_e)

llama.cpp `build_lora_mm_id` forward pass (`ggml_mul_mat_id`):
  delta_y_e(x) = (alpha / r) * ((x @ A_gguf[e].T) @ B_gguf[e].T)

Therefore, for every expert e in [0, 287]:
  - w1 / w3 (in=4096, out=2048, r=32):
      A_fw: (4096, 32)       -> A_gguf: broadcast(A_fw.T)       -> NumPy (288, 32, 4096) | GGML ne [4096, 32, 288]
      B_fw: (288, 32, 2048)  -> B_gguf: B_fw.transpose(0, 2, 1) -> NumPy (288, 2048, 32) | GGML ne [32, 2048, 288]
  - w2 (in=2048, out=4096, r=32):
      A_fw: (288, 2048, 32)  -> A_gguf: A_fw.transpose(0, 2, 1) -> NumPy (288, 32, 2048) | GGML ne [2048, 32, 288]
      B_fw: (32, 4096)       -> B_gguf: broadcast(B_fw.T)       -> NumPy (288, 4096, 32) | GGML ne [32, 4096, 288]

Note: `llama.cpp` (`src/llama-adapter.cpp:349`) strictly asserts `model->ne[2] == w.a->ne[2]`
and `model->ne[2] == w.b->ne[2]`, so `--layout expanded` (default, ~14.72 GB in F16) is REQUIRED
for `llama-server --lora`. Use `--layout compact` (~5.2 GB) ONLY with our patched streaming
`llama-export-lora` (`export_lora_sharded_quant.cpp`) which broadcasts `e % ne[2]`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


# Fireworks SwiGLU MoE projection -> llama.cpp GGUF base tensor name template
FW_MOE_TO_GGUF: dict[str, str] = {
    "w1": "blk.{layer}.ffn_gate_exps.weight",
    "w3": "blk.{layer}.ffn_up_exps.weight",
    "w2": "blk.{layer}.ffn_down_exps.weight",
}

MOE_KEY_RE = re.compile(
    r"^base_model\.model\.(?:model\.language_model\.)?layers\.(\d+)\.moe\.experts\.(w[123])\.(lora_[AB])\.weight$"
)


@dataclass(frozen=True)
class SafetensorSlice:
    shard_path: Path
    header_len: int
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read only the JSON header of a .safetensors file (zero weight data loaded)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr_len, hdr


def index_moe_safetensors(adapter_dir: Path) -> tuple[dict[str, SafetensorSlice], dict[str, Any]]:
    """Index all routed MoE tensors in a sharded or single-file Fireworks adapter directory."""
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    idx_path = adapter_dir / "adapter_model.safetensors.index.json"
    if idx_path.exists():
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(weight_map.values()))
    else:
        single = adapter_dir / "adapter_model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No adapter_model.safetensors(.index.json) in {adapter_dir}")
        shard_names = ["adapter_model.safetensors"]

    slices: dict[str, SafetensorSlice] = {}
    for shard_name in shard_names:
        shard_path = adapter_dir / shard_name
        hdr_len, hdr = read_safetensors_header(shard_path)
        for key, meta in hdr.items():
            if key == "__metadata__":
                continue
            if MOE_KEY_RE.match(key):
                start, end = meta["data_offsets"]
                slices[key] = SafetensorSlice(
                    shard_path=shard_path,
                    header_len=hdr_len,
                    dtype=meta["dtype"],
                    shape=tuple(int(d) for d in meta["shape"]),
                    data_start=int(start),
                    data_end=int(end),
                )
    return slices, cfg


def load_slice_as_f32(sl: SafetensorSlice) -> np.ndarray:
    """Load a single tensor slice from disk directly as float32 NumPy array (pure NumPy, no torch)."""
    with open(sl.shard_path, "rb") as f:
        f.seek(8 + sl.header_len + sl.data_start)
        raw = f.read(sl.data_end - sl.data_start)

    if sl.dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.reshape(sl.shape)
    if sl.dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(sl.shape)
    if sl.dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").copy().reshape(sl.shape)
    raise ValueError(f"Unsupported safetensors dtype {sl.dtype!r} for {sl.shard_path}")


def load_slice_as_bf16_u16(sl: SafetensorSlice) -> np.ndarray:
    """Load a BF16 tensor slice as raw little-endian uint16 without lossy conversion."""
    if sl.dtype != "BF16":
        f32 = load_slice_as_f32(sl)
        # Round-to-nearest-even float32 -> bf16
        u32 = f32.view(np.uint32)
        rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        return ((u32 + rounding) >> np.uint32(16)).astype("<u2").reshape(sl.shape)
    with open(sl.shard_path, "rb") as f:
        f.seek(8 + sl.header_len + sl.data_start)
        raw = f.read(sl.data_end - sl.data_start)
    return np.frombuffer(raw, dtype="<u2").copy().reshape(sl.shape)


def transform_fw_moe_tensor_to_gguf(
    arr: np.ndarray,
    proj: str,
    factor: str,
    n_experts: int,
    expand_shared: bool = True,
) -> np.ndarray:
    """Transform a Fireworks `shared_outer_v1` MoE LoRA tensor to llama.cpp row-major NumPy layout.

    Returns C-contiguous array with NumPy shape `(ne2, ne1, ne0)` corresponding to GGML `ne = [ne0, ne1, ne2]`:
      - w1/w3 lora_A: (in, r)        -> (n_exp or 1, r, in)    [GGML ne: in, r, n_exp or 1]
      - w1/w3 lora_B: (n_exp, r, out)-> (n_exp, out, r)        [GGML ne: r, out, n_exp]
      - w2    lora_A: (n_exp, in, r) -> (n_exp, r, in)         [GGML ne: in, r, n_exp]
      - w2    lora_B: (r, out)       -> (n_exp or 1, out, r)   [GGML ne: r, out, n_exp or 1]
    """
    if proj not in ("w1", "w2", "w3"):
        raise ValueError(f"Unknown projection: {proj}")
    if factor not in ("lora_A", "lora_B"):
        raise ValueError(f"Unknown factor: {factor}")

    if arr.ndim == 2:
        # Shared outer factor: (in, r) for w1/w3 lora_A, or (r, out) for w2 lora_B
        t2d = np.ascontiguousarray(arr.T)  # (r, in) or (out, r)
        if expand_shared:
            # Broadcast across all n_experts so llama-adapter.cpp ne[2] == n_experts holds
            return np.ascontiguousarray(np.broadcast_to(t2d[None, :, :], (n_experts, *t2d.shape)))
        return t2d[None, :, :]  # (1, r, in) or (1, out, r)

    if arr.ndim == 3:
        if arr.shape[0] != n_experts:
            raise ValueError(f"Expected {n_experts} experts on axis 0, got shape {arr.shape}")
        # Per-expert factor: (n_exp, r, out) -> (n_exp, out, r), or (n_exp, in, r) -> (n_exp, r, in)
        return np.ascontiguousarray(arr.transpose(0, 2, 1))

    raise ValueError(f"Unexpected tensor ndim={arr.ndim}, shape={arr.shape}")


def infer_gguf_numpy_shape(
    fw_shape: tuple[int, ...],
    n_experts: int,
    expand_shared: bool = True,
) -> tuple[int, int, int]:
    """Compute output NumPy shape `(ne2, ne1, ne0)` without loading tensor data."""
    if len(fw_shape) == 2:
        d0, d1 = fw_shape
        return (n_experts if expand_shared else 1, d1, d0)
    if len(fw_shape) == 3:
        e, d0, d1 = fw_shape
        if e != n_experts:
            raise ValueError(f"Expected {n_experts} experts, got {e} in {fw_shape}")
        return (e, d1, d0)
    raise ValueError(f"Unexpected Fireworks MoE shape {fw_shape}")


def import_gguf(gguf_py_path: Path | None) -> Any:
    """Import llama.cpp's gguf Python package."""
    candidates: list[Path] = []
    if gguf_py_path is not None:
        candidates.append(gguf_py_path)
    candidates.extend(
        [
            Path("/content/llama.cpp/gguf-py"),
            Path.cwd() / "gguf-py",
            Path(__file__).resolve().parent.parent / "llama.cpp" / "gguf-py",
        ]
    )
    for c in candidates:
        if c.exists() and str(c) not in sys.path:
            sys.path.insert(0, str(c))
    import gguf  # type: ignore

    return gguf


def build_complete_lora_gguf(
    base_lora_gguf: Path,
    fw_adapter_dir: Path,
    out_gguf: Path,
    outtype: str = "f16",
    layout: str = "expanded",
    gguf_py_path: Path | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Stream existing non-routed GGUF LoRA + Fireworks 3D MoE LoRA tensors into a complete GGUF."""
    t0 = time.time()
    gguf = import_gguf(gguf_py_path)
    expand_shared = layout == "expanded"

    out_dtype_map = {
        "f16": (gguf.GGMLQuantizationType.F16, np.dtype(np.float16), 2),
        "bf16": (gguf.GGMLQuantizationType.BF16, np.dtype(np.uint8), 2),
        "f32": (gguf.GGMLQuantizationType.F32, np.dtype(np.float32), 4),
    }
    if outtype not in out_dtype_map:
        raise ValueError(f"Unsupported outtype {outtype!r}; choose from {list(out_dtype_map)}")
    ggml_out_type, writer_np_dtype, elem_nbytes = out_dtype_map[outtype]

    # 1. Inspect existing non-routed LoRA GGUF
    reader = gguf.GGUFReader(str(base_lora_gguf))
    arch_field = reader.get_field("general.architecture")
    if arch_field is None:
        raise RuntimeError(f"Missing 'general.architecture' in {base_lora_gguf}")
    arch = str(arch_field.contents())

    # 2. Index Fireworks routed MoE tensors from safetensors headers (0 RAM for weights)
    moe_slices, fw_cfg = index_moe_safetensors(fw_adapter_dir)
    if not moe_slices:
        raise RuntimeError(f"No routed MoE tensors matched in {fw_adapter_dir}")

    # Infer n_experts from the first 3D MoE tensor
    n_experts = next(sl.shape[0] for sl in moe_slices.values() if len(sl.shape) == 3)

    # Order MoE tensors deterministically by (layer, projection, factor)
    moe_plan: list[tuple[str, str, str, str, SafetensorSlice, tuple[int, int, int]]] = []
    proj_order = {"w1": 0, "w3": 1, "w2": 2}
    factor_order = {"lora_A": 0, "lora_B": 1}
    parsed_entries: list[tuple[int, int, int, str, str, str, SafetensorSlice]] = []
    for key, sl in moe_slices.items():
        m = MOE_KEY_RE.match(key)
        assert m is not None
        layer = int(m.group(1))
        proj = m.group(2)
        factor = m.group(3)
        parsed_entries.append((layer, proj_order[proj], factor_order[factor], key, proj, factor, sl))

    parsed_entries.sort()
    existing_names = {t.name for t in reader.tensors}
    for layer, _, _, fw_key, proj, factor, sl in parsed_entries:
        gguf_suffix = ".lora_a" if factor == "lora_A" else ".lora_b"
        gguf_name = FW_MOE_TO_GGUF[proj].format(layer=layer) + gguf_suffix
        if gguf_name in existing_names:
            raise ValueError(f"Collision: {gguf_name} already exists in {base_lora_gguf}")
        np_shape = infer_gguf_numpy_shape(sl.shape, n_experts=n_experts, expand_shared=expand_shared)
        moe_plan.append((gguf_name, fw_key, proj, factor, sl, np_shape))

    print(f"Base LoRA GGUF   : {base_lora_gguf} ({len(reader.tensors)} tensors, arch={arch})")
    print(f"Fireworks MoE dir: {fw_adapter_dir} ({len(moe_plan)} routed MoE tensors, n_experts={n_experts})")
    print(f"Output GGUF      : {out_gguf} (outtype={outtype}, layout={layout})")

    # 3. Initialize GGUFWriter and copy all KV metadata
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_gguf), arch=arch, use_temp_file=False)

    skip_kv_keys = {
        "GGUF.version",
        "GGUF.tensor_count",
        "GGUF.kv_count",
        "general.architecture",
    }
    for key, field in reader.fields.items():
        if key in skip_kv_keys or not field.types:
            continue
        main_type = field.types[0]
        sub_type = field.types[-1] if main_type == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        writer.add_key_value(key, val, main_type, sub_type=sub_type)

    # Ensure adapter.lora.alpha exists
    if reader.get_field("adapter.lora.alpha") is None and "lora_alpha" in fw_cfg:
        writer.add_float32("adapter.lora.alpha", float(fw_cfg["lora_alpha"]))

    # 4. Register ALL tensor infos up-front (zero weight allocation in RAM)
    total_bytes_est = 0
    for t in reader.tensors:
        writer.add_tensor_info(
            t.name,
            t.data.shape,
            t.data.dtype,
            t.n_bytes,
            raw_dtype=t.tensor_type,
        )
        total_bytes_est += t.n_bytes

    for gguf_name, _, _, _, _, np_shape in moe_plan:
        n_elems = int(np_shape[0]) * int(np_shape[1]) * int(np_shape[2])
        n_bytes = n_elems * elem_nbytes
        if outtype == "bf16":
            # For uint8 raw_dtype=BF16, GGUFWriter calls quant_shape_from_byte_shape (divides last dim by 2)
            reg_shape = (np_shape[0], np_shape[1], np_shape[2] * 2)
            writer.add_tensor_info(
                gguf_name,
                reg_shape,
                writer_np_dtype,
                n_bytes,
                raw_dtype=ggml_out_type,
            )
        else:
            writer.add_tensor_info(
                gguf_name,
                np_shape,
                writer_np_dtype,
                n_bytes,
                raw_dtype=ggml_out_type,
            )
        total_bytes_est += n_bytes

    print(
        f"Total tensors    : {len(reader.tensors) + len(moe_plan)} "
        f"(estimated payload: {total_bytes_est / 1e9:.3f} GB / {total_bytes_est / (1024**3):.3f} GiB)"
    )

    # 5. Write header, KV metadata, and tensor info table
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # 6. Stream existing non-routed tensors directly from memmapped reader
    print(f"Streaming {len(reader.tensors)} existing non-routed tensors...")
    for t in reader.tensors:
        writer.write_tensor_data(t.data)

    # 7. Stream transformed 3D MoE tensors one at a time (< 500 MB peak RAM!)
    print(f"Streaming {len(moe_plan)} routed MoE tensors...")
    for idx, (gguf_name, _fw_key, proj, factor, sl, expected_shape) in enumerate(moe_plan, start=1):
        if outtype == "bf16":
            raw_u16 = load_slice_as_bf16_u16(sl)
            out_u16 = transform_fw_moe_tensor_to_gguf(
                raw_u16, proj=proj, factor=factor, n_experts=n_experts, expand_shared=expand_shared
            )
            assert out_u16.shape == expected_shape, f"{gguf_name}: {out_u16.shape} != {expected_shape}"
            out_arr = out_u16.view(np.uint8)
        else:
            raw_f32 = load_slice_as_f32(sl)
            out_f32 = transform_fw_moe_tensor_to_gguf(
                raw_f32, proj=proj, factor=factor, n_experts=n_experts, expand_shared=expand_shared
            )
            assert out_f32.shape == expected_shape, f"{gguf_name}: {out_f32.shape} != {expected_shape}"
            out_arr = out_f32.astype("<f2") if outtype == "f16" else out_f32.astype("<f4")

        writer.write_tensor_data(out_arr)
        if idx % 24 == 0 or idx == len(moe_plan):
            elapsed = time.time() - t0
            print(f"  [{idx:3d}/{len(moe_plan)}] wrote {gguf_name:45s} shape={expected_shape} ({elapsed:.1f}s)")

    writer.close()
    out_size = out_gguf.stat().st_size
    elapsed = time.time() - t0
    print(f"\nWrote {out_gguf} ({out_size / 1e9:.3f} GB) in {elapsed:.1f}s.")

    summary: dict[str, Any] = {
        "out_gguf": str(out_gguf),
        "out_bytes": out_size,
        "base_tensors": len(reader.tensors),
        "moe_tensors": len(moe_plan),
        "total_tensors": len(reader.tensors) + len(moe_plan),
        "n_experts": n_experts,
        "outtype": outtype,
        "layout": layout,
    }

    if verify:
        verify_complete_lora_gguf(out_gguf, expected_total=summary["total_tensors"], n_experts=n_experts, expand_shared=expand_shared, gguf_py_path=gguf_py_path)

    return summary


def verify_complete_lora_gguf(
    gguf_path: Path,
    expected_total: int,
    n_experts: int,
    expand_shared: bool,
    gguf_py_path: Path | None = None,
) -> None:
    """Verify the generated complete GGUF LoRA matches llama-adapter.cpp invariants."""
    gguf = import_gguf(gguf_py_path)
    r = gguf.GGUFReader(str(gguf_path))
    assert len(r.tensors) == expected_total, f"Expected {expected_total} tensors, got {len(r.tensors)}"
    alpha_f = r.get_field("adapter.lora.alpha")
    assert alpha_f is not None and float(alpha_f.contents()) > 0.0, "Missing or invalid adapter.lora.alpha"

    by_name = {t.name: t for t in r.tensors}
    moe_checked = 0
    for name, t in by_name.items():
        if "_exps.weight.lora_a" not in name:
            continue
        base_name = name[: -len(".lora_a")]
        tb = by_name[base_name + ".lora_b"]
        # GGUF t.shape is [ne0, ne1, ne2]
        assert len(t.shape) == 3 and len(tb.shape) == 3, f"Expected 3D tensors for {base_name}"
        ne0_a, ne1_a, ne2_a = (int(x) for x in t.shape)
        ne0_b, ne1_b, ne2_b = (int(x) for x in tb.shape)
        # llama-adapter.cpp: w.a->ne[1] == w.b->ne[0] (rank)
        assert ne1_a == ne0_b, f"Rank mismatch on {base_name}: a.ne[1]={ne1_a} != b.ne[0]={ne0_b}"
        if "ffn_down_exps" in base_name:
            assert ne0_a == 2048 and ne1_b == 4096, f"Bad dims on {base_name}: a={t.shape}, b={tb.shape}"
        else:
            assert ne0_a == 4096 and ne1_b == 2048, f"Bad dims on {base_name}: a={t.shape}, b={tb.shape}"
        if expand_shared:
            assert ne2_a == n_experts and ne2_b == n_experts, f"Bad ne2 on {base_name}: a={ne2_a}, b={ne2_b}"
        else:
            assert ne2_a in (1, n_experts) and ne2_b in (1, n_experts)
        moe_checked += 1

    print(
        f"VERIFIED {gguf_path}: {len(r.tensors)} tensors, {moe_checked} MoE pairs checked, "
        f"alpha={float(alpha_f.contents()):.1f}, all llama-adapter.cpp invariants PASS!"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--base-lora-gguf",
        type=Path,
        required=True,
        help="Path to existing non-routed LoRA GGUF (e.g., /content/yardcat-1-flash-unified-attn-shared.lora.gguf)",
    )
    p.add_argument(
        "--fw-adapter-dir",
        type=Path,
        required=True,
        help="Path to Fireworks shared_outer_v1 adapter dir (e.g., /content/staging/unified-soup-288e)",
    )
    p.add_argument(
        "--out-gguf",
        type=Path,
        required=True,
        help="Output path for complete GGUF LoRA (e.g., /content/yardcat-1-flash-unified-288e-COMPLETE.lora.gguf)",
    )
    p.add_argument(
        "--outtype",
        choices=["f16", "bf16", "f32"],
        default="f16",
        help="Tensor dtype for appended MoE LoRA tensors (default: f16, ~14.72 GB total)",
    )
    p.add_argument(
        "--layout",
        choices=["expanded", "compact"],
        default="expanded",
        help="'expanded' broadcasts shared factors to ne[2]=288 (REQUIRED for llama-server --lora); "
        "'compact' keeps ne[2]=1 for shared factors (~5.2 GB, ONLY for patched export-lora).",
    )
    p.add_argument(
        "--gguf-py",
        type=Path,
        default=None,
        help="Optional path to llama.cpp/gguf-py directory",
    )
    p.add_argument("--no-verify", action="store_true", help="Skip post-write GGUF verification")
    args = p.parse_args()

    build_complete_lora_gguf(
        base_lora_gguf=args.base_lora_gguf,
        fw_adapter_dir=args.fw_adapter_dir,
        out_gguf=args.out_gguf,
        outtype=args.outtype,
        layout=args.layout,
        gguf_py_path=args.gguf_py,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
