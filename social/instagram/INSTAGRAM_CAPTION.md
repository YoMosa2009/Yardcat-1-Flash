# YardCat-1-Flash — Instagram Carousel Caption

**Asset:** 7-slide portrait carousel (`1080×1350`, 4:5)
**Files:** `slide_01_cover.png` → `slide_07_cta.png`

---

## Caption

Reasoning models think too much.

So we ran anti-overthinking RL on native **zai-org/GLM-5.3-Flash** (320.6B total / 18B active MoE) — not a distilled student model — for **$0 cash** on Fireworks free tier, merged it directly into an unpruned 288-expert 2-bit GGUF with a custom C++ streaming merger (±0 B bloat), and ran an identical 92-task Colab A100 showdown.

Here’s what actually happened (raw JSONs included):

→ **84.7% Frontier Overall (#1)** — beats even Full 320 GB FP8 Stock GLM-5.3-Flash (79.2%) by **+5.5 pts**
→ **95.0% Unseen OOD General Work** in **9.6 mean thinking tokens** — **58× fewer** than Muse-Glimmer-1.5-30B (559 tok) and **22× fewer** than Qwen4-35B-A3B (213 tok) for the exact same accuracy
→ **+22.2 pts AIME Math** vs Stock in local 2-bit GGUF (`55.6% → 77.8%`)
→ **69.0% OAA Efficiency AUC (#1)** · **88.9% HumanEval+** (`181` tok) · **0.0% degenerative loops**
→ **647 mean Frontier think tokens** (lowest in the showdown)

**What we tested and threw away** (zero silent lobotomy):
✗ 1.56-bit `IQ1_S` (`5.6%` AIME math)
✗ 50% `REAP50` expert pruning (`44–72%` loops)
✗ 33% exact 2nd-order `HOPE` pruning (`16.7%` probe)
✓ Shipped unpruned **288E `UD-Q2_K_XL` (`102 GiB`)**

**Runs on consumer hardware:**
Minimum `12 GB VRAM + 16 GB RAM` with **128K context** (`~6.0 GiB` brainstem + `~1.4 GiB` `q8_0` KV cache + tiered GPU/RAM LRU expert cache + async Direct-I/O NVMe streaming via `llama.cpp --moe-cache-fit`).

**Open weights. Open code. Raw JSONs.**
MIT Weights · Apache-2.0 Code
• GitHub: `github.com/YoMosa2009/Yardcat-1-Flash`
• GGUF: `huggingface.co/MalxTech/YardCat-1-Flash-GGUF`
• LoRA: `huggingface.co/MalxTech/YardCat-1-Flash-LoRA`
• Drop `SETUP_FOR_AGENTS.md` into your coding agent to auto-configure `llama.cpp` for your GPU.

Save this post if you run local LLMs. Which model do you want benchmarked next on the 92-task harness?

#OpenWeights #LocalLLM #MachineLearning #AIResearch #ReinforcementLearning #MixtureOfExperts #LlamaCpp #OpenSourceAI #DeepLearning #AIEngineering #GLM #Quantization #EdgeAI #BuildInPublic #YardCatAI
