#!/usr/bin/env bash
# Verified Minimum-Spec Launcher for YardCat-1-Flash-288E-UD-Q2_K_XL (101.25 GiB)
# Target: 12 GB VRAM + 16 GB System RAM + PCIe NVMe SSD (Linux, 128K Context)
# Uses latest mainline llama.cpp (b13435+): -cmoe, Direct-I/O, --cache-ram 0,
# native embedded MTP (--spec-type draft-mtp --spec-draft-n-max 2), and
# hybrid KDA prefix caching (--cache-reuse-hybrid --reasoning-preserve).
set -euo pipefail

MODEL_PATH="${1:-./yardcat-1-flash/UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf}"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-11436}"
HOST_CACHE_MIB="${HOST_CACHE_MIB:-11264}"   # 11 GiB on 16 GB Linux RAM (leaves ~5 GiB for OS)
THREADS="${THREADS:-6}"
THREADS_BATCH="${THREADS_BATCH:-8}"

export LLAMA_MOE_CACHE_DIRECT_IO=1

exec "$LLAMA_SERVER" \
  -m "$MODEL_PATH" \
  -ngl 999 -cmoe -lm dio \
  --moe-cache-fit --moe-cache-host-mib "$HOST_CACHE_MIB" --moe-cache-cpu-share 0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.7 \
  -ub 512 -b 2048 \
  -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift \
  --cache-ram 0 --cache-reuse 256 --cache-reuse-hybrid -sps 0.5 \
  -fa on --jinja --reasoning-format auto --reasoning-preserve --reasoning-budget-enable \
  -np 1 -t "$THREADS" -tb "$THREADS_BATCH" \
  --host "$HOST" --port "$PORT"
