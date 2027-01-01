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

### Verified Hardware Profiles (`YardCat-1-Flash-288E-UD-Q2_K_XL`, `102 GiB`)

| Machine Profile | Recommended Flags | Expected Behavior |
| :--- | :--- | :--- |
| **12 GB VRAM + 16 GB RAM + NVMe SSD** (Minimum Spec) | `-ngl 999 -ot "\.ffn_(gate\|up\|down)_exps\.=CPU" --moe-cache-fit -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified -fa on` | Brainstem (~6.0 GiB) + 128K KV (~1.4 GiB) + ~3 GiB GPU LRU cache in VRAM; ~8–11 GiB Host RAM LRU cache; async Direct-I/O on NVMe. |
| **24 GB VRAM + 64–128 GB RAM** | Same flags (`--moe-cache-fit` auto-expands GPU LRU to ~15 GiB & pins experts in RAM) | Zero disk reads after warmup! |
| **80 GB VRAM (A100/H100) + 128 GB+ RAM** | Same flags (`--moe-cache-fit` allocates ~67.7 GiB GPU LRU cache) | Verified `23.3 tok/s` single-stream, `~45 tok/s` across `-np 4`. |
| **Apple Silicon 128 GB+ Unified Memory** | `-ngl 999 --fit on -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified -fa on` | 100% unified-memory resident via Metal. |

> **Important Note on Top-K Expert Routing:** Keep **native Top-8** (default) for full `84.72%` Frontier accuracy. Passing `--override-kv glm5-next.expert_used_count=int:6` boosts decode speed `+11%` to `+22%` (`23.3 → 25.8 tok/s` code, `21.6 → 26.3 tok/s` reasoning), but our 16-task probe measured a real accuracy drop (`62.5%`), so only use Top-6 for casual fast chat — never for hard math/coding.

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

**Windows (PowerShell):**
```powershell
.\llama.cpp\build\bin\Release\llama-server.exe `
  -m .\yardcat-1-flash\UD-Q2_K_XL\YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf `
  -ngl 999 `
  -ot "\.ffn_(gate|up|down)_exps\.=CPU" `
  --moe-cache-fit `
  -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified -fa on --jinja `
  --host 127.0.0.1 --port 11436
```

**Linux / macOS:**
```bash
./llama.cpp/build/bin/llama-server \
  -m ./yardcat-1-flash/UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf \
  -ngl 999 \
  -ot "\.ffn_(gate|up|down)_exps\.=CPU" \
  --moe-cache-fit \
  -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified -fa on --jinja \
  --host 127.0.0.1 --port 11436
```

### 4B. Start the Effort & Sampling Proxy (Recommended)

GLM-5.3-Flash defaults silently to `Reasoning Effort: Max` if `chat_template_kwargs.reasoning_effort` isn't sent. Our proxy enforces clean `low`/`high`/`max` routing and our verified sampling defaults (`temperature=0.85`, `top_p=0.95`, `min_p=0.02`, `repeat_penalty=1.0`):

```bash
pip install fastapi uvicorn httpx
GLM53_DEFAULT_EFFORT=low python deploy/glm53_effort_proxy.py --tier full --host 127.0.0.1 --port 11437
```

Point any OpenAI-compatible client (Open WebUI, Cursor, Cline, Aider, Antigravity) at `http://127.0.0.1:11437/v1` and select model `yardcat-1-flash-low`, `yardcat-1-flash-high`, or `yardcat-1-flash-max`.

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
