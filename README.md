<p align="center">
  <img src="assets/yardcat-wordmark.jpg" alt="YardCat AI — Open-Weight Research Lab" width="100%" />
</p>

<p align="center">
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/Weights-MIT-FF3B1F?style=flat-square&labelColor=111112" alt="Weights License: MIT"></a>
  <a href="LICENSE-APACHE"><img src="https://img.shields.io/badge/Code_%26_Tooling-Apache--2.0-F5F4F0?style=flat-square&labelColor=111112" alt="Code License: Apache-2.0"></a>
  <a href="https://huggingface.co/zai-org/GLM-5.3-Flash"><img src="https://img.shields.io/badge/Base-GLM--5.3--Flash_(320.6B%2F18B)-111112?style=flat-square&labelColor=F5F4F0" alt="Base Architecture"></a>
  <img src="https://img.shields.io/badge/Min_Hardware-12GB_VRAM_%2B_16GB_RAM-111112?style=flat-square&labelColor=F5F4F0" alt="Minimum Hardware">
  <img src="https://img.shields.io/badge/Context-128K_Native-FF3B1F?style=flat-square&labelColor=111112" alt="128K Context">
</p>

# YardCat-1-Flash

**Think Less. Think Smarter. Run Anywhere.**

**YardCat-1-Flash** is an open-source, open-weight frontier reasoning release by **Mosa Al-Saegh ([YardCat AI](https://github.com/YoMosa2009/Yardcat-1-Flash) · [GGUF Weights (MIT)](https://huggingface.co/MalxTech/YardCat-1-Flash-GGUF) · [PEFT & GGUF LoRA (MIT)](https://huggingface.co/MalxTech/YardCat-1-Flash-LoRA))**, built directly on native **`zai-org/GLM-5.3-Flash`** (**320.6B total / 18B active MoE**, MIT licensed — **not a distilled student model**).

- **Technical Report & Full RL / Merger / Ablation Methodology:** [`TRAINING_METHODOLOGY.md`](TRAINING_METHODOLOGY.md)
- **Ready-to-Run Local GGUF (`102 GiB`, 4 shards, MIT):** [`huggingface.co/MalxTech/YardCat-1-Flash-GGUF`](https://huggingface.co/MalxTech/YardCat-1-Flash-GGUF)
- **Full 1,244-Tensor RL Model-Soup LoRA (`unified-soup-288e` + `992`-tensor GGUF LoRA, MIT):** [`huggingface.co/MalxTech/YardCat-1-Flash-LoRA`](https://huggingface.co/MalxTech/YardCat-1-Flash-LoRA)

Through multi-mode **Anti-Overthinking RL**, **Trajectory Model-Soup LoRA merging** (`0.65 * v4-s6 + 0.35 * v3-frontier`), and **in-flight Unsloth-imatrix GGUF baking** (preserving all 288 experts with zero double-quantization drift), **`YardCat-1-Flash-288E-UD-Q2_K_XL`** (`102 GiB`) finishes **#1 across our entire 92-task Colab A100 Showdown**:

- **`84.72%`** on the 72-task Frontier Eval (**`+5.55%`** over BOTH Stock `UD-Q2_K_XL` `79.17%` *and* Full 320 GB FP8 Stock `79.17%`; **`+2.78%`** over `Muse-Glimmer-1.5-30B`, **`+6.94%`** over `Qwen4-35B-A3B`, **`+11.11%`** over `Inkling-2-Mini`)
- **`+22.22%`** jump on AIME Math (`55.56% → 77.78%`) while cutting thinking tokens `-18%`
- **`95.0%`** on 20 **unseen out-of-distribution (OOD) General Work tasks** (`+15.0%` over Stock `80.0%`, `100%` JSON/tool, `100%` instruction following, `100%` long-context) in **`9.6` mean think tokens** (**22×–58× fewer** than local 30B–35B contenders!)
- **`68.98%`** OAA Thinking-Efficiency AUC (**#1 overall**), **`647.0`** mean Frontier think tokens (**lowest**), **`0.0%`** loops
- Runs natively on **12 GB+ VRAM + 16 GB+ System RAM + NVMe** with **128K context** using mainline `llama.cpp` `--moe-cache-fit` (`6.0 GiB` brainstem + `~1.4 GiB` 128K `q8_0` KV cache fit completely inside 12 GB VRAM!).

> **Want your AI coding agent (Claude Code, Antigravity, Cursor, Codex, Cline) to install & launch YardCat-1-Flash for you?**
> Hand it **[`SETUP_FOR_AGENTS.md`](SETUP_FOR_AGENTS.md)** — it contains automated hardware detection, tested `llama.cpp` build & `--moe-cache-fit` commands, the effort proxy, and smoke tests for Windows, Linux, and macOS.

---

## Verified Benchmarks (100% Unedited Raw JSONs Included)

All 5 Colab A100 models were evaluated on the **exact same 92-task harness** (`src/run_colab_showdown.py`): 72 hard held-out Frontier tasks (AIME 2024+2025, HumanEval+, GPQA-Diamond, 10-way MMLU-Pro, Trivial Calibration) + 20 unseen real-world General Work OOD tasks (JSON/tool calling, strict instruction following, Python debugging, long-context extraction). Raw unedited JSONs live in `benchmarks/` and on [Hugging Face](https://huggingface.co/MalxTech/YardCat-1-Flash-GGUF/tree/main/benchmarks).

### Fig. 2 — Head-to-Head Local GGUF Showdown (Colab A100, 92 Tasks)

<p align="center">
  <img src="assets/benchmark-showdown.svg" alt="Fig. 2 — YardCat-1-Flash vs. Stock & Local Contenders" width="100%" />
</p>

| Model (All Run on Exact Same 92-Task Harness) | Footprint | 72-Task Frontier | OAA Efficiency AUC | Frontier Think Tok | Loops | AIME Math | HumanEval+ Code | GPQA + MMLU-Pro | Unseen OOD (20) | OOD Think Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YardCat-1-Flash-288E-UD-Q2_K_XL` (Ours)** | **`102 GiB`** | **`84.72%`** | **`68.98%`** | **`647.0`** | **`0.0%`** | **`77.78%`** | **`88.89%`** (`181` tok) | **`77.78%`** | **`95.0%`** | **`9.6`** |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | `15.7 GB` | `81.94%` | `43.98%` | `1,686.3` | `1.39%` | `77.78%` | `83.33%` (`1,931` tok) | `72.22%` | `95.0%` | `558.9` |
| `Stock GLM-5.3-Flash-UD-Q2_K_XL` *(same base, 0 RL)* | `102 GiB` | `79.17%` | `66.67%` | `721.1` | `0.0%` | `55.56%` | `88.89%` (`282` tok) | `77.78%` | `80.0%` | `12.4` |
| `Qwen4-35B-A3B-UD-Q4_K_XL` | `36.6 GB` | `77.78%` | `68.06%` | `757.5` | `1.39%` | `61.11%` | `88.89%` (`422` tok) | `66.67%` | `95.0%` | `213.4` |
| `Inkling-2-Mini-UD-Q4_K_XL` | `17.6 GB` | `73.61%` | `47.22%` | `1,486.6` | `4.17%` | `55.56%` | `88.89%` (`1,400` tok) | `61.11%` | `85.0%` | `401.4` |

> **Full-Precision FP8 Reference:** On Fireworks AI, unmodified **Full FP8 Stock `GLM-5.3-Flash` (~320 GB)** scored **`79.17%`** on the exact same 72 Frontier tasks — identical to Stock `UD-Q2_K_XL` (`79.17%`). Our `102 GiB` local GGUF **`YardCat-1-Flash-288E-UD-Q2_K_XL` (`84.72%`) beats even full 320 GB FP8 Stock by `+5.55%`**.

---

### Fig. 1 — Anti-Overthinking RL Trajectory (Fireworks Free-Tier Training)

<p align="center">
  <img src="assets/benchmark-rl-progress.svg" alt="Fig. 1 — YardCat-1-Flash Anti-Overthinking RL Trajectory" width="100%" />
</p>

| Fireworks Checkpoint (Full Precision) | Overall (72 Tasks) | OAA AUC | Mean Think Tokens | Loops | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stock `zai-org/GLM-5.3-Flash` | `79.2%` | — | `848` | — | Baseline |
| `v3-frontier` (Stage 1A, Step 16) | `84.0%` (`+4.8%`) | `68.8%` | **`767`** | `0.0%` | `83.3%` GPQA+MMLU-Pro, `85.4%` `low` mode |
| `v4-s6` (Stage 1B Annealed, Step 6 Peak) | **`85.4%` (`+6.2%`)** | **`69.6%`** | `820` | **`0.0%`** | `72.2%` AIME, `94.4%` HumanEval+, `89.6%` `high` mode |
| **Merged Model-Soup (`0.65·v4-s6 + 0.35·v3`) → Baked `UD-Q2_K_XL`** | **`84.72%`** *(local GGUF!)* | **`68.98%`** | **`647.0`** | **`0.0%`** | `95.0%` unseen OOD in `9.6` think tokens |

---

## Honest Compression Ablations (Why We Refused to Ship a Lobotomized Pruned/1-Bit Build)

Before releasing weights, we empirically tested every major MoE compression axis on `GLM-5.3-Flash` using the exact same Colab A100 eval harness and **refused to ship anything that degraded general intelligence**:

| Compression Tested | Size | Measured Result | Verdict |
| :--- | :---: | :--- | :--- |
| **1.56-bit `IQ1_S`** (`Maya-XS`, 288E) | `73 GB` | AIME math collapsed to **`5.56%`** (`13.89%` loops); unmodified Stock `Maya-XS IQ1_S` also scored **`0/4 (0%)`** on AIME. | **Rejected** — 1.5-bit breaks multi-step math. |
| **50% `REAP50` Pruning** (`144E`, `IQ3_M`) | `78 GB` | Code-biased pruning dropped chemistry/STEM experts (confirmed by upstream paired eval: **44–72% token-cap loops** on MMLU-Pro/GPQA). | **Rejected** — severe general-knowledge collapse. |
| **33% Exact 2nd-Order `HOPE`** (`192E`, bit-exact GGUF slice, 24.5K balanced 5-domain tokens) | `70 GiB` | `mean_rel_output_err = 8.34%`, `max_rel_err = 29.8%`; without multi-million-token retraining, 12-task Frontier probe dropped to **`16.7%`** (lost chemistry nomenclature). | **Rejected** — zero-shot pruning breaks GLM-5.3's fine-grained 288E coalitions. |
| **Top-6 Routing Override** (`expert_used_count=int:6` on `288E`) | `102 GiB` | `+11%` to `+22%` faster (`23.3 → 25.8 tok/s` code, `21.6 → 26.3 tok/s` reasoning), but dropped 16-task probe to **`62.5%`**. | **Optional fast-chat toggle only** — **Top-8 kept as default**. |
| **Unpruned `288E UD-Q2_K_XL` + Baked RL Soup** | **`102 GiB`** | **`84.72%` Frontier (#1), `68.98%` OAA (#1), `647` think tok, `95.0%` OOD (`9.6` tok), `0.0%` loops.** | **SHIPPED!** Zero lobotomy. |

---

## Architecture & Memory Budget (`12 GB VRAM + 16 GB RAM`, `128K` Context)

Verified live via `llama.cpp` `common_moe_cache_fit`:

```text
+-----------------------------------------------------------------------+
|  GPU VRAM (12 GB Minimum — NVIDIA CUDA / AMD ROCm)                    |
|  ├── ~6.0 GiB    : ALL non-routed params (8.9B: stem, shared experts, |
|  │                 34 KDA + 11 NoPE KPool-DSA, routers, lm_head)      |
|  ├── ~1.4 GiB    : 128K KV cache (-ctk q8_0 -ctv q8_0 --kv-unified)   |
|  │                 + ~71 MB fixed recurrent state for 34 KDA layers   |
|  ├── ~1.2 GiB    : Compute buffers + OS headroom                      |
|  └── ~3.0+ GiB   : Hot GPU LRU routed-expert cache (--moe-cache-fit)  |
+-----------------------------------------------------------------------+
|  SYSTEM RAM (16 GB Minimum — DDR3 / DDR4 / DDR5)                      |
|  └── 8–11 GiB    : Host RAM LRU routed-expert cache                   |
+-----------------------------------------------------------------------+
|  STORAGE (PCIe NVMe Gen3/4/5 Recommended)                             |
|  └── Mainline llama.cpp async Direct-I/O (--moe-cache-fit) avoids     |
|      OS page-cache thrashing during cold expert fetches               |
+-----------------------------------------------------------------------+
```

---

## Quickstart (`12 GB VRAM + 16 GB RAM`, `128K` Context)

Download the 4-shard Flagship release directly from **[`huggingface.co/MalxTech/YardCat-1-Flash-GGUF`](https://huggingface.co/MalxTech/YardCat-1-Flash-GGUF)** (`UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-0000{1..4}-of-00004.gguf`, `102 GiB` total).

### 1. Launch `llama-server` (Latest Mainline `llama.cpp` with `--moe-cache-fit`)

```bash
# Minimum Spec (12 GB VRAM + 16 GB RAM + NVMe — use --moe-cache-host-mib 8192 on Windows, 11264 on Linux)
LLAMA_MOE_CACHE_DIRECT_IO=1 llama-server \
  -m UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf \
  -ngl 999 -cmoe -lm dio \
  --moe-cache-fit --moe-cache-host-mib 8192 --moe-cache-cpu-share 0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.7 \
  -ub 512 -b 2048 \
  -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified --no-context-shift \
  --cache-ram 0 --cache-reuse 256 --cache-reuse-hybrid -sps 0.5 \
  -fa on --jinja --reasoning-format auto --reasoning-preserve --reasoning-budget-enable \
  -np 1 -t 6 -tb 8 \
  --host 127.0.0.1 --port 11436
```

### 2. Recommended Sampling & Universal Agent-Harness Proxy

Empirically verified sampling settings (**never use `temperature < 0.60`, `top_k > 0` triple-truncation, or `repeat_penalty > 1.05` on GLM-5.3 reasoning!**):
- **Coding / Agents (`low` + `tools`, default):** `temperature = 0.70`, `top_p = 0.95`, `min_p = 0.01`, **`top_k = 0`**, `repeat_penalty = 1.0`, `clear_thinking = false` (Preserved Thinking)
- **Deep Reasoning (`high`):** `temperature = 0.80`, `top_p = 0.95`, `min_p = 0.01`, **`top_k = 0`**, `repeat_penalty = 1.0`
- **Use our universal proxy** (adds server-side LRU `reasoning_content` re-injection for OpenAI harnesses that strip thoughts, zero-TTFT empty-content & leaked-`<tool_call>` recovery, and clean `developer`/`tool` normalization):

```bash
python deploy/glm53_effort_proxy.py --tier full --default-effort low --host 127.0.0.1 --port 11437
```

---

## Dual Open-Source & Open-Weight Licensing

- **Model Weights, LoRAs & GGUFs:** **[MIT (`LICENSE-MIT`)](LICENSE-MIT)**, cleanly preserving upstream `zai-org/GLM-5.3-Flash`.
- **Training Scripts, 3D MoE LoRA Tools, Eval Harness & Effort Proxy:** **[Apache-2.0 (`LICENSE-APACHE`)](LICENSE-APACHE)**.

---

## Credits & Links

- **Author & Lab:** Mosa Al-Saegh — **YardCat AI** ([`github.com/YoMosa2009/Yardcat-1-Flash`](https://github.com/YoMosa2009/Yardcat-1-Flash) · [`huggingface.co/MalxTech/YardCat-1-Flash-GGUF`](https://huggingface.co/MalxTech/YardCat-1-Flash-GGUF))
- **Upstream Base & Quant Recipe:** [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT) · [`unsloth/GLM-5.3-Flash-GGUF`](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) Dynamic 2.0 imatrix
- **Local Inference Engine:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`glm5-next` + `--moe-cache-fit`)
