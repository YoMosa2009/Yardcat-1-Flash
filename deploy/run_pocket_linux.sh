#!/usr/bin/env bash
# Slow-Storage & Minimum-Spec Optimized Launcher for YardCat-1-Flash-Pocket (~70 GiB, ik_llama.cpp)
# Supports: nvme | sata | usb3 | hdd | usb2 | ram64 on 12 GB VRAM + 16 GB (or 64 GB) RAM (Linux)
set -euo pipefail

MODEL_PATH="${1:-./yardcat-1-flash-pocket/YardCat-1-Flash-Pocket-288E-IQ1_KT_MIX-00001-of-00003.gguf}"
STORAGE_TIER="${STORAGE_TIER:-nvme}"   # nvme | sata | usb3 | hdd | usb2 | ram64
LLAMA_SERVER="${LLAMA_SERVER:-./ik_llama.cpp/build/bin/llama-server}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-11436}"
CTX_SIZE="${CTX_SIZE:-32768}"
THREADS="${THREADS:-6}"
THREADS_BATCH="${THREADS_BATCH:-8}"

EXTRA_ARGS=()
if [[ "$STORAGE_TIER" == "ram64" ]]; then
  # 64 GB RAM + 12 GB VRAM: 100% RAM+VRAM resident -> 0 disk reads even on USB 2.0 / HDD!
  EXTRA_ARGS+=(-ub 1024 -b 2048 --no-mmap)
else
  # 16 GB RAM disk-backed profiles: tight ubatch + 32K KV maximizes hot-expert cache!
  EXTRA_ARGS+=(-ub 256 -b 1024)
fi

exec "$LLAMA_SERVER" \
  -m "$MODEL_PATH" \
  -ngl 999 \
  -ot '\.ffn_(gate|up|down)_exps\.=CPU' \
  -c "$CTX_SIZE" -ctk q8_0 -ctv q8_0 \
  -fa on --jinja \
  -np 1 -t "$THREADS" -tb "$THREADS_BATCH" \
  "${EXTRA_ARGS[@]}" \
  --host "$HOST" --port "$PORT"
