# r/LocalLLaMA Launch Post Draft — YardCat-1-Flash

**Suggested Title (pick one):**
- `[Release] YardCat-1-Flash: Anti-Overthinking RL on Native 320.6B/18B GLM-5.3-Flash — 84.72% Frontier (#1 over Stock FP8, Muse-Glimmer-30B, Qwen4-35B-A3B, Inkling-2-Mini) & 95% Unseen OOD in 9.6 Think Tokens (MIT / Apache-2.0)`
- `[Release] I trained Anti-Overthinking RL on native 320B GLM-5.3-Flash ($0 cash, MIT weights): beats full FP8 Stock (+5.55%), Muse-Glimmer-30B, Qwen4-35B-A3B & Inkling-2-Mini on local GGUF + honest ablation of why we rejected IQ1_S, REAP50 & HOPE pruning`

**Suggested Flair:** `Resources` or `New Model`

**Attach / Embed Media:**
1. `release/video/yardcat-1-flash-launch-1080p.mp4`
2. `release/assets/benchmark-showdown.svg` (convert to PNG if Reddit strips SVG)
3. `release/assets/benchmark-rl-progress.svg`

---

Hey r/LocalLLaMA,

I'm Mosa Al-Saegh (**YardCat AI** / `YoMosa2009`), and today I'm open-sourcing **YardCat-1-Flash** — weights (**MIT**) and full code, LoRA conversion tools, eval harness, and setup guide (**Apache-2.0**).

### TL;DR — Zero Hype, Zero Distill, All Raw Benchmark JSONs Published
- **Base:** Native `zai-org/GLM-5.3-Flash` (**320.6B total / 18B active MoE**, MIT) — **NOT a distilled student model**.
- **Training:** Multi-mode **Anti-Overthinking RL** (Dr. GRPO + DAPO Clip-Higher + MoE Router Replay + Trajectory Model-Soup LoRA `0.65·v4-s6 + 0.35·v3-frontier`) across all 3 native effort modes (`low`, `high`, `max`).
- **Baking:** Custom in-flight Unsloth-imatrix GGUF merger (`export_lora_sharded_quant.cpp`) that bakes all 1,014 high-precision (`Q5_K`/`Q6_K`/`Q8_0`) brainstem + KDA + MLA + shared-expert RL weights into `UD-Q2_K_XL` (`102 GiB`) while copying all 288 `IQ2_XS`/`IQ3_XXS` routed experts bit-for-bit (`±0 B` bloat, zero double-quantization drift).
- **Real Local GGUF Score (92-Task Colab A100 Showdown — 72 Frontier + 20 Unseen OOD General Work):**
  - **`84.72%` Frontier (#1)** — beats Stock `UD-Q2_K_XL` (`79.17%`), beats full 320 GB FP8 Stock (`79.17%`), beats `Muse-Glimmer-1.5-30B` (`81.94%`), `Qwen4-35B-A3B` (`77.78%`), and `Inkling-2-Mini` (`73.61%`)!
  - **`+22.22%` jump on AIME Math** (`55.56% → 77.78%`) while using **18% fewer thinking tokens**!
  - **`95.0%` on 20 Unseen OOD General Work tasks** (`+15.0%` over Stock `80.0%`) in **`9.6` mean think tokens** (**22×–58× fewer** than local 30B–35B models!).
  - **`68.98%` OAA Efficiency AUC (#1)**, **`647.0` mean Frontier think tokens (lowest)**, **`0.0%` loops**.

---

### 1. Head-to-Head Local GGUF Showdown (Exact Same 92-Task Colab A100 Harness)

Every model below was run on the exact same script (`src/run_colab_showdown.py`): 72 hard held-out Frontier tasks (AIME 24+25, HumanEval+, GPQA-Diamond, 10-way MMLU-Pro, Trivial Calibration) + 20 brand-new unseen OOD General Work tasks (JSON/tool calling, strict instruction following, Python debugging, long-context extraction). Raw JSONs are in the HF repo under `benchmarks/`.

| Model | Size | 72-Task Frontier | OAA AUC | Think Tok | Loops | AIME | HumanEval+ | GPQA+MMLU-Pro | Unseen OOD (20) | OOD Think Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YardCat-1-Flash-288E-UD-Q2_K_XL` (Ours)** | **`102 GiB`** | **`84.72%`** | **`68.98%`** | **`647.0`** | **`0.0%`** | **`77.78%`** | **`88.89%`** | **`77.78%`** | **`95.0%`** | **`9.6`** |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | `15.7 GB` | `81.94%` | `43.98%` | `1,686.3` | `1.39%` | `77.78%` | `83.33%` | `72.22%` | `95.0%` | `558.9` |
| `Stock GLM-5.3-Flash-UD-Q2_K_XL` *(0 RL)* | `102 GiB` | `79.17%` | `66.67%` | `721.1` | `0.0%` | `55.56%` | `88.89%` | `77.78%` | `80.0%` | `12.4` |
| `Qwen4-35B-A3B-UD-Q4_K_XL` | `36.6 GB` | `77.78%` | `68.06%` | `757.5` | `1.39%` | `61.11%` | `88.89%` | `66.67%` | `95.0%` | `213.4` |
| `Inkling-2-Mini-UD-Q4_K_XL` | `17.6 GB` | `73.61%` | `47.22%` | `1,486.6` | `4.17%` | `55.56%` | `88.89%` | `61.11%` | `85.0%` | `401.4` |

Notice the thinking efficiency gap: `Muse-Glimmer-1.5-30B` burns `1,686` Frontier think tokens (`43.98%` OAA) and `559` OOD think tokens; **`YardCat-1-Flash` scores +2.78% higher overall while thinking 2.6× less on hard Frontier tasks (`647` tok) and 58× less on everyday OOD tasks (`9.6` tok)!**

---

### 2. Honest Compression Ablation — Why We Refused to Ship a Pruned or 1.5-Bit Build

We actually tested smaller native compressions on the A100 and threw away everything that lobotomized the model:
- **1.56-bit `IQ1_S` (`Maya-XS`, `73 GB`):** AIME math collapsed to **`5.56%`** (even unmodified Stock `IQ1_S` scored `0/4`). **Dropped.**
- **50% `REAP50` (`144E`, `78 GB`, `IQ3_M`):** Code-biased pruning erased chemistry/STEM experts (confirming upstream paired evals showing 44–72% token-cap loops on GPQA/MMLU-Pro). **Dropped.**
- **33% Exact 2nd-Order `HOPE` (`192E`, `70 GiB`):** We wrote a custom C++ `cb_eval` profiler (`hope_profile.cpp`) computing the exact per-layer `288 × 288` weighted expert output Gram matrix across 24,576 balanced leak-free tokens and bit-exact sliced GGUF experts with zero re-quantization. Even at 33% pruning (`mean_rel_output_err = 8.34%`), zero-shot pruning without massive retraining dropped Frontier to `16.7%` at 12/72 and broke organic chemistry nomenclature. **Dropped.**
- **Top-6 Routing (`expert_used_count=int:6`):** Boosted single-stream decode `+11%` to `+22%` (`23.3 → 25.8 tok/s` code, `21.6 → 26.3 tok/s` reasoning), but dropped a 16-task probe to `62.5%` — so we keep **Top-8 as default** and only mention Top-6 as an optional fast-chat toggle.

**Takeaway:** GLM-5.3-Flash's 288 fine-grained experts have very little zero-shot redundancy. Keeping all 288 experts at `UD-Q2_K_XL` (`102 GiB`) preserves **100%** of full FP8 Stock (`79.17% → 79.17%`) and lets our RL lift it to **`84.72%`**.

---

### 3. Running `102 GiB` on `12 GB VRAM + 16 GB RAM` with `128K` Context

Verified with latest mainline `llama.cpp`'s **`--moe-cache-fit`**:
- All non-routed weights (`~8.9B` brainstem: embeddings, 3 dense layers, 34 KDA + 11 NoPE KPool-DSA attention, 42 shared experts, routers, `lm_head`) take only **`~6.0 GiB` VRAM**.
- 128K `q8_0` KV cache (`--kv-unified`) takes only **`~1.4 GiB` VRAM** (34 KDA layers have fixed ~71 MB recurrent state!).
- `--moe-cache-fit` fills remaining VRAM + system RAM with 2-tier LRU hot expert caches and automatically switches cold NVMe reads to async Direct-I/O:

```bash
llama-server \
  -m UD-Q2_K_XL/YardCat-1-Flash-288E-UD-Q2_K_XL-00001-of-00004.gguf \
  -ngl 999 -ot "\.ffn_(gate|up|down)_exps\.=CPU" --moe-cache-fit \
  -c 131072 -ctk q8_0 -ctv q8_0 --kv-unified -fa on --jinja \
  --host 127.0.0.1 --port 11436
```

- **Sampling:** Use `temperature=0.85, top_p=0.95, min_p=0.02, repeat_penalty=1.0` + our included `deploy/glm53_effort_proxy.py` (fixes GLM-5.3's silent fallback to `Reasoning Effort: Max`).
- **Agent-Ready Setup:** Hand `SETUP_FOR_AGENTS.md` to Claude Code / Cursor / Antigravity / Codex to automate setup for your hardware.

---

### Links
- **Hugging Face GGUF (MIT Weights, 4-shard `UD-Q2_K_XL` & Raw 92-Task JSONs):** https://huggingface.co/MalxTech/YardCat-1-Flash-GGUF
- **Hugging Face LoRA (MIT 1,244-tensor RL Model-Soup PEFT + GGUF LoRA):** https://huggingface.co/MalxTech/YardCat-1-Flash-LoRA
- **GitHub (Apache-2.0 Code, RL Recipe, Custom GGUF Merger, Methodology & `SETUP_FOR_AGENTS.md`):** https://github.com/YoMosa2009/Yardcat-1-Flash

Happy to share any details on the Dr. GRPO + Model-Soup RL setup, the custom streaming GGUF LoRA merger, or our HOPE pruning ablation!
