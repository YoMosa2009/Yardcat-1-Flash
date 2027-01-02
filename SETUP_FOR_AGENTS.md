# `SETUP_FOR_AGENTS.md` — Universal Local Inference Setup for YardCat-1-Flash

> **AI-Agent & Human Ready Guide (12 GB+ VRAM · 16 GB+ System RAM · 128K Context)**
>
> **For Humans:** Follow Steps 1–5 below.
> **For Coding Agents (Claude Code, Antigravity, Cursor, Codex, Cline, Aider):** Paste this file (or its raw GitHub URL) directly into your agent and say: *"Read `SETUP_FOR_AGENTS.md` and set up YardCat-1-Flash locally for my hardware."*

---

## Agent Execution Contract (Read First If You Are an AI Agent)

Execute these steps in order without guessing hardware specs:

1. **Probe Hardware:** Detect OS, GPU VRAM, total System RAM, free disk space (needs **>= 115 GB free** on an NVMe SSD or fast disk), and CUDA/ROCm/Metal toolchain.
2. **Download Verified Flagship Weights:** Download all 4 shards of `UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-0000{1..4}-of-00004.gguf` (`102 GiB` total) from `https://huggingface.co/MalxTech/YardCat-1-Flash-GGUF`.
3. **Build Latest Mainline `llama.cpp`:** Must include `glm5-next` (PR #27773+) and `--moe-cache-fit` (PR #29887 / #30966+).
4. **Launch `llama-server` + `deploy/glm53_effort_proxy.py`:** Pin all non-routed brainstem tensors (~6.0 GiB) + 128K `q8_0` KV cache (~1.4 GiB) to VRAM, offload routed experts via `-ot "\.ffn_(gate|up|down)_exps\.=CPU"`, and enable `--moe-cache-fit` (automatically sizes GPU + Host RAM LRU expert caches and async Direct-I/O for your exact hardware!).
5. **Run the Smoke Test** (Step 5) and report the live OpenAI-compatible endpoint (`http://127.0.0.1:11437/v1`), verified `low`/`high`/`max` effort routing, and measured `tok/s`.

---

## Step 1: Hardware Preflight

**Windows (PowerShell):**
```powershell
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
Get-PhysicalDisk | Select-Object FriendlyName, MediaType, BusType, @{N='GB';E={[math]::Round($_.Size/1GB,0)}}
```

**Linux:**
```bash
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || rocm-smi --showmeminfo vram
free -h && df -h .
lsblk -d -o NAME,ROTA,TRAN,SIZE,MODEL
```

**macOS (Apple Silicon Unified Memory — 128 GB+ runs 100% in unified memory):**
```bash
sysctl hw.memsize && system_profiler SPDisplaysDataType | grep -E "Chipset|VRAM|Total Number"
```

### Verified Hardware Profiles (`YardCat-1-Flash-288E-UD-Q2_K_XL`, `101.25 GiB`)

> **Important 16 GB RAM & Speculative Guardrails (Empirically Verified):**
> 1. **Always pass `--cache-ram 0` on 16 GB RAM systems** — `llama-server` otherwise silently defaults `--cache-ram` to `8,192 MiB`, colliding with the MoE host cache and causing Windows `pagefile.sys` thrashing.
> 2. **Confidence-gated embedded native MTP + `ngram-mod` (`blk.45.nextn.*`)** (`llama.cpp` PR `#29928`, `b13077+`): 100% lossless! On disk-backed 16 GB RAM rigs, cap **`--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80`** (per our Disk Speculative Crossover proof: uncapped `N>=3` or low `p_min` causes rejected-draft cold disk misses); on RAM-resident rigs (`64–167 GB RAM`) use `--spec-draft-n-max 3 --spec-draft-p-min 0.5` for **~1.6×–2.3×** faster coding decode!
> 3. **Rebalance 16 GB VRAM/RAM cache (`-c 32768 -ub 256` default; override to `-c 131072` when you need full 128K):** Trimming KV + ubatch scratch frees extra VRAM for the GPU MoE LRU cache (`+35–50%` faster NVMe decode on 12 GB VRAM).
> 4. **Use `-cmoe` instead of arbitrary `-ot` regexes** with `--moe-cache-fit` (avoids `llama.cpp` Issue `#35042` OOM bug), keep **native Top-8** (never override to Top-5/6 or Top-10/12!), and keep **`--reasoning-preserve`** (never `--no-reasoning-preserve`).

| Machine Profile | Recommended Flags | Expected Behavior |
| :--- | :--- | :--- |
| **12 GB VRAM + 16 GB RAM + NVMe SSD** (Minimum Spec) | `LLAMA_MOE_CACHE_DIRECT_IO=1` + `-ngl 999 -cmoe -lm dio --moe-cache-fit --moe-cache-host-mib 9216` *(Win; `11776` Linux)* `--moe-cache-cpu-share 0 --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80 -ub 256 -b 2048 -c 32768` *(or `131072`)* `-ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift --cache-ram 0 --cache-reuse 256 -sps 0.5 -fa on --jinja --reasoning-format auto --reasoning-preserve` | Brainstem + KV + expanded GPU LRU in VRAM; 9–11.5 GiB pinned Host RAM LRU; Direct-I/O NVMe (3.3×–4× faster than `mmap` thrash); zero swap. |
| **24 GB VRAM + 64 GB RAM + NVMe** | Same with `--moe-cache-host-mib 45056 --moe-cache-cpu-share 0.25 --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 --cache-ram 4096 -ub 2048 -b 2048` | ~14–15 GiB GPU LRU + ~44 GiB RAM LRU; minimal disk reads. *(128 GB RAM: drop `-lm dio` & `--moe-cache-host-mib` for 0 disk reads!)* |
| **80 GB VRAM (A100/H100) + 167 GB RAM** | `-ngl 999 -cmoe --moe-cache-fit --moe-cache-mib 52000 --moe-cache-cpu-share 0 --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 --spec-draft-p-min 0.5 -ub 2048 -b 2048 -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift --cache-ram 16384 --cache-reuse 256 -sps 0.5 -fa on --jinja --reasoning-format auto --reasoning-preserve -np 2` | 100% RAM+VRAM resident (`0` disk reads); **~38–55+ tok/s** with native MTP + `ngram-mod` (`23–28 tok/s` without MTP). |
| **Apple Silicon 128 GB+ Unified Memory** | `-ngl 999 --fit on --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift --cache-reuse 256 -sps 0.5 -fa on --jinja --reasoning-format auto --reasoning-preserve` | 100% unified-memory resident via Metal. |

---

## Step 2: Download Weights (102 GiB, 4 Shards, MIT License)

```bash
pip install -U huggingface_hub
HF_XET_HIGH_PERFORMANCE=1 hf download MalxTech/YardCat-1-Flash-GGUF \
  --include "UD-Q2_K_XL/*" \
  --local-dir ./yardcat-1-flash
```

---

## Step 3: Build Latest Mainline `llama.cpp`

**Linux (NVIDIA CUDA):**
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j"$(nproc)" --target llama-server llama-cli
```

**Windows (PowerShell + CUDA Toolkit + Visual Studio Build Tools):**
```powershell
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel --target llama-server llama-cli
# Binary lands at: .\build\bin\Release\llama-server.exe
```

**macOS (Apple Silicon Metal):**
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j"$(sysctl -n hw.ncpu)" --target llama-server llama-cli
```

---

## Step 4: Launch `llama-server` + Effort Proxy

### 4A. Start `llama-server`

> **Ready-to-Run Scripts Included:** You can run `deploy/run_12gb_windows.ps1` (Windows) or `deploy/run_12gb_linux.sh` (Linux) directly, or invoke `llama-server` with the exact verified flags below. On 12 GB VRAM + 16 GB RAM, always pass `-ub 256 -b 2048 --cache-ram 0 -lm dio` + `LLAMA_MOE_CACHE_DIRECT_IO=1` and cap `--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80`.

**Windows (PowerShell — 12 GB VRAM + 16 GB RAM + NVMe):**
```powershell
$env:LLAMA_MOE_CACHE_DIRECT_IO = "1"
.\llama.cpp\build\bin\Release\llama-server.exe `
  -m .\yardcat-1-flash\UD-Q2_K_XL\YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf `
  -ngl 999 -cmoe -lm dio `
  --moe-cache-fit --moe-cache-host-mib 9216 --moe-cache-cpu-share 0 `
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80 `
  -ub 256 -b 2048 `
  -c 32768 -ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift `
  --cache-ram 0 --cache-reuse 256 -sps 0.5 `
  -fa on --jinja --reasoning-format auto --reasoning-preserve `
  -np 1 -t 6 -tb 8 `
  --host 127.0.0.1 --port 11436
```

**Linux (12 GB VRAM + 16 GB RAM + NVMe):**
```bash
LLAMA_MOE_CACHE_DIRECT_IO=1 ./llama.cpp/build/bin/llama-server \
  -m ./yardcat-1-flash/UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf \
  -ngl 999 -cmoe -lm dio \
  --moe-cache-fit --moe-cache-host-mib 11776 --moe-cache-cpu-share 0 \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-p-min 0.80 \
  -ub 256 -b 2048 \
  -c 32768 -ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift \
  --cache-ram 0 --cache-reuse 256 -sps 0.5 \
  -fa on --jinja --reasoning-format auto --reasoning-preserve \
  -np 1 -t 6 -tb 8 \
  --host 127.0.0.1 --port 11436
```

*(Need full 128K context? Pass `-c 131072` — or `-ContextSize 131072` / `CTX_SIZE=131072` in the launcher scripts. Optional zero-retrain brainstem calibration: pass `--lora <path-to-residual-brainstem.gguf>` via `deploy/layer_selective_lora_calibrator.py`, which runs 100% in GPU VRAM with zero speed loss.)*

### 4B. Start the Universal OpenAI Effort & Agent-Harness Proxy (Strongly Recommended)

`deploy/glm53_effort_proxy.py` makes YardCat-1-Flash 100% drop-in compatible with every AI coding harness (Claude Code, Antigravity, Cursor, Cline, Roo Code, Codex, Open WebUI, Aider) and implements all 5 empirically verified GLM-5.3 fixes:
- **Server-Side LRU `reasoning_content` Cache & Transparent Re-Injection:** Standard OpenAI harnesses strip `reasoning_content` on Turn `t+1`, causing tool-loop amnesia and breaking KDA/KV prefix caching. The proxy caches `reasoning_content` on both JSON & SSE responses and transparently re-injects it on follow-up turns!
- **Deterministic Zero-TTFT Empty-Content & Leaked-`<tool_call>` Recovery:** Prevents rare empty `content: ""` replies when YardCat's Anti-Overthinking RL skips `</think>` on simple direct-JSON prompts (works for both JSON and SSE streaming with zero latency penalty).
- **Mid-Thread `developer`/`system` Hygiene:** Folds mid-thread reminders cleanly into the preceding `tool` observation (or preserves `system`) instead of rewriting to `user`, preventing GLM-5.3's `ns.last_user_index` from wiping interleaved thinking.
- **Smart Preserved Thinking (`clear_thinking=False` with `tools`) + Template Crash Guards:** Defaults to Z.AI's native Preserved Thinking when tools are active (always respecting caller overrides), unconditionally coerces `content: None -> ""`, validates `tool_calls.function.arguments` as JSON objects, deduplicates `tool_call_id`s, and maps Anthropic `thinking.budget_tokens`.
- **Verified Sweet-Spot Sampling (`top_k=0`, `top_p=0.95`, `min_p=0.01`, `repeat_penalty=1.0`, plus `top_n_sigma=1.45–1.50` & code-safe `DRY` on `high`/`max`/`3d`):** Lifts brittle harness `temperature < 0.60` (e.g. `0.0`) to `0.65` (tools/JSON) or `0.70` (chat), prunes noisy high-temp logit tails with temperature-invariant pre-softmax `Top-nσ`, and pairs native effort modes with generous safety-net `reasoning_budget_tokens` ceilings.
- **Zero-Retrain 3D/Spatial Auto-Routing + 5-Dialect Geometric Critic (`deploy/spatial_3d_critic.py` + `deploy/spatial_ttc_proxy_upgrade.py`):** Automatically detects Three.js, Blender `bpy`, OpenSCAD, Roblox Luau, OBJ, and GLSL-SDF prompts (`< 0.1 ms`), elevates thinking budget (`>= 4096`) to prevent Anti-Overthinking under-budgeting, injects a dialect-exact **Parametric Anchor-Graph Protocol** (preventing KDA state erasure & coordinate-axis bugs), and — when using **`yardcat-1-flash-3d`** or `--verify-3d` on non-streaming requests — runs a `5.7 ms` CPU geometric audit + automatic 1-turn prefix-cached coordinate repair (`x_yardcat_3d_verification`).

```bash
pip install fastapi uvicorn httpx
python deploy/glm53_effort_proxy.py --tier full --default-effort low --verify-3d --host 127.0.0.1 --port 11437
```

*(Pass `--api-key yc-your-secret` if exposing over a tunnel; omit for passwordless local `127.0.0.1` access. Pass `--no-auto-3d-routing` to disable automatic 3D scaffolding.)*

Point any OpenAI-compatible client at **`http://127.0.0.1:11437/v1`** and pick your mode:

| Model ID | Safety Thinking Cap | Verified Sampling (`top_k=0`, `repeat_penalty=1.0`) | `clear_thinking` Default | Best For |
| :--- | :---: | :--- | :---: | :--- |
| **`yardcat-1-flash-low`** *(or `yardcat-1-flash`)* | **`2,048`** *(tools)* / **`1,536`** *(chat)* | `temp=0.70, top_p=0.95, min_p=0.01` | `false` *(tools)* / `true` *(chat)* | Everyday coding harnesses & multi-step agents *(recommended default)* |
| **`yardcat-1-flash-high`** | **`4,096` tokens** | `temp=0.80, top_p=0.95, min_p=0.01, top_n_sigma=1.50, dry=0.50` | `false` *(tools)* / `true` *(chat)* | Hard debugging, architecture & STEM |
| **`yardcat-1-flash-3d`** | **`4,096` tokens** | `temp=0.68, top_p=0.95, min_p=0.01, top_n_sigma=1.45, dry=0.55` | **`false`** | 3D modeling (Three.js, Blender `bpy`, OpenSCAD, Roblox Luau, OBJ) w/ Anchor-Graph + `5.7 ms` 3D Critic & 1-turn repair |
| **`yardcat-1-flash-max`** | **Uncapped (`-1`)** | `temp=0.90, top_p=0.95, min_p=0.01, top_n_sigma=1.50, dry=0.50` | `false` *(tools)* / `true` *(chat)* | Competition math & hardest reasoning |
| **`yardcat-1-flash-instant`** *(opt-in only)* | **`0` tokens** | `temp=0.65, top_p=0.95, min_p=0.01` | `true` | Fast one-shot chat only *(not recommended for complex agents)* |

*(You can override any request's cap directly by passing `"reasoning_budget_tokens": 512` in the OpenAI request body.)*

---

## Step 5: Smoke Test (Verify Output, Concise Thinking & `tok/s`)

```bash
curl -s http://127.0.0.1:11437/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "yardcat-1-flash-low",
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
    "temperature": 0.85,
    "top_p": 0.95,
    "min_p": 0.02,
    "repeat_penalty": 1.0,
    "max_tokens": 256
  }'
```

Expected output: concise thinking (~5–15 tokens), exact answer `391`, `finish_reason: "stop"`, zero repetition loops.
