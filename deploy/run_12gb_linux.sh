#!/usr/bin/env bash
# Verified Minimum-Spec Launcher for YardCat-1-Flash-288E-UD-Q2_K_XL (101.25 GiB)
# Target: 12 GB VRAM + 16 GB System RAM + PCIe NVMe SSD (Linux, 32K/128K Context)
# Uses latest mainline llama.cpp (b13435+): -cmoe, Direct-I/O, --cache-ram 0,
# rebalanced cache (-c 32768 -ub 256), confidence-gated native MTP + ngram-mod
# (--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80),
# and hybrid KDA prefix caching (--cache-reuse 256 -sps 0.5 --reasoning-preserve).
set -euo pipefail

MODEL_PATH="${1:-./yardcat-1-flash/UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf}"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
LORA_PATH="${LORA_PATH:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-11436}"
CTX_SIZE="${CTX_SIZE:-32768}"               # 32K default maximizes VRAM expert cache; override CTX_SIZE=131072 for full 128K
HOST_CACHE_MIB="${HOST_CACHE_MIB:-11776}"   # ~11.5 GiB on 16 GB Linux RAM (leaves ~4.5 GiB for OS)
THREADS="${THREADS:-6}"
THREADS_BATCH="${THREADS_BATCH:-8}"

export LLAMA_MOE_CACHE_DIRECT_IO=1

EXTRA_ARGS=()
if [[ -n "$LORA_PATH" ]]; then
  EXTRA_ARGS+=(--lora "$LORA_PATH")
fi

exec "$LLAMA_SERVER" \
  -m "$MODEL_PATH" \
  -ngl 999 -cmoe -lm dio \
  --moe-cache-fit --moe-cache-host-mib "$HOST_CACHE_MIB" --moe-cache-cpu-share 0 \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80 \
  -ub 256 -b 2048 \
  -c "$CTX_SIZE" -ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift \
  --cache-ram 0 --cache-reuse 256 -sps 0.5 \
  -fa on --jinja --reasoning-format auto --reasoning-preserve \
  -np 1 -t "$THREADS" -tb "$THREADS_BATCH" \
  "${EXTRA_ARGS[@]}" \
  --host "$HOST" --port "$PORT"
