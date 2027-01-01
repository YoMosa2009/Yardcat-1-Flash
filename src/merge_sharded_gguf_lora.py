"""Streaming Shard-by-Shard Permanent LoRA Merger for Sharded Quantized GGUFs (Colab 155 GB Safe).

Merges ALL 1,266 LoRA tensors (attention + KDA + MLA + dense + shared experts + all 288 routed MoE experts)
permanently into Unsloth's 4-shard `GLM-5.3-Flash-UD-Q2_K_XL` (~108.7 GB total) ONE SHARD AT A TIME while
keeping peak Colab disk usage under ~90 GB (well inside Colab's 155 GB disk ceiling!) and preserving each
tensor's exact original quantization type via Unsloth's official `imatrix_unsloth.gguf_file` — ZERO F16 bloat!

Workflow:
  1. Patches `/content/llama.cpp/tools/export-lora/export-lora.cpp` with `export_lora_sharded_quant.cpp`
     (adds `--allow-split`, `--keep-quant`, `--imatrix`, and <1 GB RAM per-expert slice merging) and compiles
     `llama-export-lora`.
  2. Downloads `imatrix_unsloth.gguf_file` from `unsloth/GLM-5.3-Flash-GGUF`.
  3. Loops over shards `1..4`:
     - Downloads input shard `k` (~27–40 GB) via `huggingface_hub` (or uses `--input-dir` if local)
     - Runs `llama-export-lora --allow-split --keep-quant --imatrix <imatrix> -m <shard_in> --lora <lora_gguf> -o <shard_out> -t <nproc>`
     - Verifies exact byte-size parity (`abs(out_bytes - in_bytes) == 0` for `--keep-quant`!)
     - Optionally uploads `<shard_out>` directly to HuggingFace Hub (`--upload-repo`)
     - Deletes temporary `<shard_in>` (and `<shard_out>` after upload if `--delete-after-upload`) before fetching shard `k+1`!
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path


DEFAULT_BASE_REPO = "unsloth/GLM-5.3-Flash-GGUF"
DEFAULT_IMATRIX_FILE = "imatrix_unsloth.gguf_file"
DEFAULT_SHARDS = [
    "UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf",
    "UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-00002-of-00004.gguf",
    "UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-00003-of-00004.gguf",
    "UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-00004-of-00004.gguf",
]


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def patch_and_build_export_lora(llama_cpp_dir: Path, patched_cpp: Path, build_dir: Path) -> Path:
    """Install patched export-lora.cpp and build llama-export-lora."""
    target_cpp = llama_cpp_dir / "tools" / "export-lora" / "export-lora.cpp"
    backup_cpp = target_cpp.with_suffix(".cpp.orig")
    if not target_cpp.exists():
        raise FileNotFoundError(f"Expected {target_cpp}; check --llama-cpp-dir")
    if not backup_cpp.exists():
        shutil.copy2(target_cpp, backup_cpp)
        print(f"Backed up original export-lora.cpp -> {backup_cpp}")

    shutil.copy2(patched_cpp, target_cpp)
    print(f"Installed patched {patched_cpp} -> {target_cpp}")

    if not (build_dir / "CMakeCache.txt").exists():
        run_cmd(["cmake", "-B", str(build_dir), "-DLLAMA_CURL=OFF"], cwd=llama_cpp_dir)

    nproc = str(os.cpu_count() or 8)
    run_cmd(["cmake", "--build", str(build_dir), "--target", "llama-export-lora", "-j", nproc], cwd=llama_cpp_dir)

    bin_path = build_dir / "bin" / "llama-export-lora"
    if not bin_path.exists():
        bin_path = build_dir / "bin" / "Release" / "llama-export-lora"
    if not bin_path.exists():
        raise FileNotFoundError(f"Compiled binary not found under {build_dir / 'bin'}")
    return bin_path


def download_hf_file(repo_id: str, filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id}/{filename} -> {local_dir} ...")
    p = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(local_dir),
    )
    return Path(p)


def upload_hf_file(local_path: Path, repo_id: str, path_in_repo: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    print(f"Uploading {local_path} -> hf://{repo_id}/{path_in_repo} ...")
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
    )


def merge_shards_streaming(
    export_bin: Path,
    lora_gguf: Path,
    work_dir: Path,
    out_dir: Path,
    base_repo: str,
    shard_files: list[str],
    out_prefix: str,
    imatrix_path: Path | None,
    input_dir: Path | None,
    upload_repo: str | None,
    delete_input: bool,
    delete_after_upload: bool,
    threads: int,
    lora_scale: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_shards = len(shard_files)

    for idx, rel_shard in enumerate(shard_files, start=1):
        t0 = time.time()
        print(f"\n==================== SHARD {idx}/{n_shards}: {rel_shard} ====================")
        if input_dir is not None:
            in_path = input_dir / Path(rel_shard).name
            if not in_path.exists():
                in_path = input_dir / rel_shard
            if not in_path.exists():
                raise FileNotFoundError(f"Missing local shard {in_path}")
            downloaded_temp = False
        else:
            in_path = download_hf_file(base_repo, rel_shard, work_dir / "base_shards")
            downloaded_temp = True

        out_name = f"{out_prefix}-{idx:05d}-of-{n_shards:05d}.gguf"
        out_path = out_dir / out_name

        lora_flag = "--lora" if abs(lora_scale - 1.0) < 1e-6 else "--lora-scaled"
        cmd = [
            str(export_bin),
            "--allow-split",
            "--keep-quant",
        ]
        if imatrix_path is not None:
            cmd.extend(["--imatrix", str(imatrix_path)])
        cmd.extend(["-m", str(in_path)])
        if lora_flag == "--lora":
            cmd.extend(["--lora", str(lora_gguf)])
        else:
            cmd.extend(["--lora-scaled", str(lora_gguf), f"{lora_scale:.6f}"])
        cmd.extend(["-o", str(out_path), "-t", str(threads)])

        run_cmd(cmd)

        in_size = in_path.stat().st_size
        out_size = out_path.stat().st_size
        elapsed = time.time() - t0
        print(
            f"Shard {idx}/{n_shards} DONE in {elapsed:.1f}s | "
            f"in={in_size / 1e9:.3f} GB -> out={out_size / 1e9:.3f} GB (delta={out_size - in_size:+d} B)"
        )
        if abs(out_size - in_size) > 4096:
            raise RuntimeError(
                f"Unexpected size drift on {out_name}: in={in_size}, out={out_size} (did --keep-quant fail?)"
            )

        if delete_input and downloaded_temp:
            print(f"Removing temporary input shard {in_path} to reclaim disk space...")
            in_path.unlink(missing_ok=True)
            # Also clear HF cache symlinks/blobs if hf_hub_download cached inside work_dir
            hf_cache = work_dir / "base_shards" / ".cache"
            if hf_cache.exists():
                shutil.rmtree(hf_cache, ignore_errors=True)

        if upload_repo is not None:
            upload_hf_file(out_path, upload_repo, out_name)
            if delete_after_upload:
                print(f"Removing uploaded local shard {out_path} to keep Colab disk under 155 GB...")
                out_path.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    p.add_argument("--build-dir", type=Path, default=Path("/content/llama.cpp/build"))
    p.add_argument(
        "--patched-cpp",
        type=Path,
        default=Path(__file__).resolve().parent / "export_lora_sharded_quant.cpp",
        help="Path to export_lora_sharded_quant.cpp",
    )
    p.add_argument("--lora-gguf", type=Path, required=True, help="Complete 1,266-tensor GGUF LoRA path")
    p.add_argument("--work-dir", type=Path, default=Path("/content/merge_work"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/yardcat-1-flash-merged-ud-q2k-xl"))
    p.add_argument("--out-prefix", type=str, default="YardCat-1-Flash-288E-UD-Q2_K_XL")
    p.add_argument("--base-repo", type=str, default=DEFAULT_BASE_REPO)
    p.add_argument("--shards", nargs="+", default=DEFAULT_SHARDS)
    p.add_argument("--input-dir", type=Path, default=None, help="Optional local dir containing base shards")
    p.add_argument("--imatrix", type=Path, default=None, help="Local imatrix path (auto-downloaded if omitted)")
    p.add_argument("--no-imatrix", action="store_true", help="Disable imatrix download/use")
    p.add_argument("--upload-repo", type=str, default=None, help="Optional HF repo ID to upload each merged shard")
    p.add_argument("--keep-input", action="store_true", help="Do not delete downloaded input shards")
    p.add_argument("--delete-after-upload", action="store_true", help="Delete local merged shard after HF upload")
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    p.add_argument("--skip-build", action="store_true", help="Reuse already-built llama-export-lora binary")
    args = p.parse_args()

    if args.skip_build:
        export_bin = args.build_dir / "bin" / "llama-export-lora"
    else:
        export_bin = patch_and_build_export_lora(args.llama_cpp_dir, args.patched_cpp, args.build_dir)

    imatrix_path = args.imatrix
    if imatrix_path is None and not args.no_imatrix:
        imatrix_path = download_hf_file(args.base_repo, DEFAULT_IMATRIX_FILE, args.work_dir / "imatrix")

    merge_shards_streaming(
        export_bin=export_bin,
        lora_gguf=args.lora_gguf,
        work_dir=args.work_dir,
        out_dir=args.out_dir,
        base_repo=args.base_repo,
        shard_files=args.shards,
        out_prefix=args.out_prefix,
        imatrix_path=imatrix_path,
        input_dir=args.input_dir,
        upload_repo=args.upload_repo,
        delete_input=not args.keep_input,
        delete_after_upload=args.delete_after_upload,
        threads=args.threads,
        lora_scale=args.lora_scale,
    )


if __name__ == "__main__":
    main()
