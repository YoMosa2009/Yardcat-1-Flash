# X (Twitter) 6-Tweet Launch Thread — YardCat-1-Flash

> All numbers below are 100% real, unedited Colab A100 + Fireworks benchmark results (raw JSONs published in `MalxTech/YardCat-1-Flash-GGUF/benchmarks`). Convert SVGs to crisp 2x PNGs before posting to X.

---

### Tweet 1 / 6 — The Hook + 15s 1080p Announcement Film
**[ATTACH: `release/video/yardcat-1-flash-launch-1080p.mp4`]**

Introducing **YardCat-1-Flash** — open-weight, open-source frontier reasoning built on native **320.6B/18B MoE (`GLM-5.3-Flash`)**.

Not a distilled student model. Real local GGUF scores on our 92-task Colab A100 Showdown:
• **84.72% Frontier (#1)** — beats Stock FP8 (+5.55%), Muse-Glimmer-30B, Qwen4-35B-A3B & Inkling-2-Mini
• **95.0% Unseen OOD General Work** (+15% vs Stock) in **9.6 think tokens**
• **0.0% loops** | **128K context on 12 GB VRAM + 16 GB RAM**
• Weights: **MIT** | Code: **Apache-2.0**

Thread on the RL, honest compression ablations & how to run it locally 🧵👇

---

### Tweet 2 / 6 — Head-to-Head Local GGUF Showdown (92 Tasks)
**[ATTACH: `release/assets/benchmark-showdown.svg` *(export as PNG)*]**

Exact same 92-task harness on Colab A100 (72 held-out Frontier + 20 unseen OOD General Work, zero benchmaxxing):

• **YardCat-1-Flash-288E (`UD-Q2_K_XL`):** **84.72%** Frontier | **68.98%** OAA | **647** tok | **95.0%** OOD (**9.6** tok)
• `Muse-Glimmer-1.5-30B`: 81.94% | 43.98% OAA | 1,686 tok | 95.0% OOD (559 tok)
• `Stock GLM-5.3-Flash` (`UD-Q2_K_XL`): 79.17% | 66.67% OAA | 721 tok | 80.0% OOD (12.4 tok)
• `Qwen4-35B-A3B`: 77.78% | 68.06% OAA | 758 tok | 95.0% OOD (213 tok)
• `Inkling-2-Mini`: 73.61% | 47.22% OAA | 1,487 tok | 85.0% OOD (401 tok)

**2.6× fewer** Frontier think tokens & **58× fewer** OOD think tokens than Muse-Glimmer — with **+2.78% higher accuracy** and **0.0% loops**.

---

### Tweet 3 / 6 — Anti-Overthinking RL Breakdown
**[ATTACH: `release/assets/benchmark-rl-progress.svg` *(export as PNG)*]**

How did our local `102 GiB` GGUF beat even unmodified **320 GB FP8 Stock** (`79.17%`) by `+5.55%`?

Multi-mode Anti-Overthinking RL (**Dr. GRPO + DAPO Clip-Higher + MoE Router Replay + Trajectory Model-Soup LoRA `0.65·v4-s6 + 0.35·v3-frontier`**) across `low`, `high`, and `max` effort modes:
• AIME Math: **55.56% → 77.78% (+22.22%!)** with **-18% fewer** think tokens
• HumanEval+ Code: **88.89%** with **-36% fewer** think tokens (`181` vs Stock `282`, vs Muse `1,931`)
• Unseen OOD Instruction Following: **60% → 100% (+40%)**
• Unseen OOD Long-Context: **80% → 100% (+20%)**

---

### Tweet 4 / 6 — Honest Compression Ablations (Why We Refused to Ship a Lobotomized Prune)
**[ATTACH: `release/assets/yardcat-wordmark.jpg`]**

We didn't ship a smaller pruned or 1.5-bit tier — because we actually benchmarked them and threw away everything that broke general intelligence:

❌ `1.56-bit IQ1_S` (73 GB): AIME math collapsed to 5.56% (Stock IQ1_S: 0/4)
❌ `50% REAP50` (144E, 78 GB): erased chemistry/STEM (44–72% token-cap loops)
❌ `33% 2nd-order HOPE` (192E, 70 GiB, zero-shot bit-exact slice): 8.34% layer error still broke chemistry nomenclature
✅ **Unpruned `288E UD-Q2_K_XL` (102 GiB) + baked RL Soup:** **84.72% Frontier, 95.0% OOD, 0.0% loops!**

---

### Tweet 5 / 6 — Running 320.6B / 128K Context on 12 GB VRAM + 16 GB RAM
**[NO ATTACHMENT OR TERMINAL SCREENSHOT]**

Why native `GLM-5.3-Flash` fits `12 GB VRAM + 16 GB RAM` with **128K context**:
• Entire 8.9B non-routed brainstem = only **~6.0 GiB VRAM**
• 128K `q8_0` KV cache (`--kv-unified`) = only **~1.4 GiB VRAM** (34 KDA linear layers have ~71 MB fixed state!)
• Mainline `llama.cpp` `--moe-cache-fit` auto-sizes GPU + Host RAM LRU hot expert caches + async Direct-I/O on NVMe
• Included `deploy/glm53_effort_proxy.py` prevents silent fallback to `Reasoning Effort: Max`

Paste `SETUP_FOR_AGENTS.md` into Claude Code / Cursor / Antigravity / Codex to automate setup!

---

### Tweet 6 / 6 — Open Weights, Open Code, Raw JSONs
**[ATTACH: `release/assets/yardcat-icon.jpg`]**

Everything is live, open-weight, and reproducible:

• **Hugging Face GGUF (MIT Weights + Raw 92-Task JSONs):**
  https://huggingface.co/MalxTech/YardCat-1-Flash-GGUF
• **Hugging Face LoRA (MIT 1,244-Tensor RL Model-Soup PEFT + GGUF LoRA):**
  https://huggingface.co/MalxTech/YardCat-1-Flash-LoRA
• **GitHub (Apache-2.0 Code, RL Recipe, Custom GGUF Merger & `SETUP_FOR_AGENTS.md`):**
  https://github.com/YoMosa2009/Yardcat-1-Flash

Built by @YoMosa2009 / **YardCat AI** on top of MIT-licensed `zai-org/GLM-5.3-Flash`.
