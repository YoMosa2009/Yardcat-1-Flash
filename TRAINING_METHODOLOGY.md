# YardCat-1-Flash — Technical Report & Training Methodology

**Authors:** Mosa Al-Saegh (YardCat AI)  
**Base Architecture:** Native `zai-org/GLM-5.3-Flash` (`320.6B` total / `18B` active MoE, 45 layers: 3 dense + 42 sparse MoE with 288 routed experts + 1 shared expert, Top-8 routing, 34 KDA linear-attention + 11 NoPE KPool-DSA full-attention layers, MIT License)  
**Weights License:** MIT · **Code & Tooling License:** Apache-2.0

---

## 1. Objective & Design Principles

`YardCat-1-Flash` was engineered around three strict constraints:

1. **No Student Distillation:** Preserve the full native `320.6B/18B` `GLM-5.3-Flash` knowledge base and architecture rather than distilling down to a smaller dense or 30B student model.
2. **Anti-Overthinking Reasoning Efficiency:** Improve hard multi-step accuracy (AIME math, HumanEval+ coding, GPQA-Diamond, MMLU-Pro) *while simultaneously reducing wasted thinking tokens* across all three native reasoning modes (`low`, `high`, `max`) and maintaining zero repetition loops (`0.0%`).
3. **Zero-Lobotomy Local Deployment:** Target consumer hardware (`12 GB+ VRAM` + `16 GB+ System RAM` + NVMe SSD, `128K` context) via lossless systems engineering (`llama.cpp` `--moe-cache-fit` + in-flight imatrix GGUF baking) and empirically reject any quantization or pruning scheme that breaks general intelligence.

---

## 2. Multi-Mode Anti-Overthinking Reinforcement Learning

Training was executed using the Fireworks AI Serverless RL Training API (`src/train_glm53_thinkless_rl.py`, `src/rewards.py`) directly on `accounts/fireworks/models/glm-5p3-flash` with LoRA rank `r = 32`, `alpha = 64` across all attention, KDA linear-attention, dense MLP, shared-expert, and routed-expert projections (`1,244` LoRA tensors).

### 2.1 Algorithm & Stabilization

- **Dr. GRPO Advantage Estimation:** Removes per-group standard-deviation normalization bias so high-variance math/code prompts do not distort gradient magnitudes relative to crisp low-variance prompts.
- **DAPO Clip-Higher:** Asymmetric PPO clipping (`clip_low = 0.20`, `clip_high = 0.28`) preserves exploration of concise, high-accuracy reasoning trajectories without collapsing entropy.
- **MoE Router Replay:** Replays rollout routing assignments during policy updates to prevent expert-routing drift across the 288 routed experts.
- **Zero-KL / Pure Verifiable Reward:** Relies strictly on deterministic programmatic verifiers (exact mathematical symbolic/numeric equivalence, sandboxed unit-test execution, exact multiple-choice extraction, JSON/format verification) rather than a learned reward model.

### 2.2 Verifiable Anti-Overthinking Reward Shaping (`src/rewards.py`)

Each rollout is scored on two axes:

1. **Correctness (`R_acc ∈ {0, 1}`):** Strictly verified against ground truth (math answer equivalence, Python execution against full HumanEval+ test suites, exact MC choice, or trivial factual match).
2. **Mode-Conditioned Length & Loop Shaping (`R_eff`):**
   - **Never rewards wrong short answers:** Length efficiency bonuses apply *only* when `R_acc = 1`, preventing reward hacking into terse guessing.
   - **Effort-Mode Targets:** Every training prompt is sampled across native `low`, `high`, and `max` effort prompts (`chat_template_kwargs.reasoning_effort`) with mode-calibrated thinking token targets so trivial prompts solve in `< 15` think tokens while AIME problems retain full multi-step depth.
   - **Strict Anti-Loop Penalty:** Any n-gram repetition degeneracy or max-token truncation incurs an immediate hard penalty, driving loop rate to **`0.0%`** across every checkpoint.

### 2.3 Curriculum & Two-Stage RL Progression

- **Stage 1A (`v3-frontier`, `data/v3_frontier_rl.jsonl`):** Balanced frontier corpus spanning AIME 2024/2025-style competition math, HumanEval+ algorithmic code, GPQA-Diamond & 10-way MMLU-Pro STEM reasoning, and trivial calibration tasks across all three effort modes.
  - **Step 16 (`glm53-flash-thinkless-v3-frontier`):** **`84.0%`** overall (`+4.8%` vs. Stock FP8 `79.2%`), **`68.8%`** OAA AUC, **`767`** mean think tokens, **`0.0%`** loops; notably achieved `83.3%` on GPQA+MMLU-Pro and `85.4%` in `low` effort mode.
- **Stage 1B (`v4-s6` Annealed Cosine LR Continuation):** Continued from `v3-frontier` with an annealed learning rate to sharpen competition math and code execution without erasing general STEM calibration.
  - **Step 6 Peak (`glm53-flash-thinkless-v4-s6`):** **`85.4%`** overall (`+6.2%` vs. Stock FP8 `79.2%`), **`69.6%`** OAA AUC, **`820`** mean think tokens, **`0.0%`** loops; achieved `72.2%` AIME, `94.4%` HumanEval+, and `89.6%` in `high` effort mode.

### 2.4 Trajectory Model-Soup LoRA Merging (`src/merge_lora_soup.py`)

Rather than forcing a trade-off between `v4-s6`'s peak math/coding reasoning and `v3-frontier`'s lowest thinking-token footprint and peak STEM/low-mode calibration, we formed an exact linear **Trajectory Model-Soup** in LoRA delta space:

$$\Delta W_{\text{soup}} = 0.65 \cdot \Delta W_{\text{v4-s6}} + 0.35 \cdot \Delta W_{\text{v3-frontier}}$$

Implemented via exact `SVD`-preserving rank-`32` factorized merging per tensor (`src/merge_lora_soup.py`), producing the unified `1,244`-tensor MIT-licensed PEFT adapter published at [`MalxTech/YardCat-1-Flash-LoRA`](https://huggingface.co/MalxTech/YardCat-1-Flash-LoRA).

---

## 3. Custom Streaming In-Flight GGUF LoRA Merger

Applying a `3D` MoE LoRA adapter at runtime in `llama.cpp` incurred severe CPU overhead (`0.80 tok/s`) because routed expert adapters (`blk.*.ffn_{gate,up,down}_exps`) are stored as packed 3D tensors. Naive dequantization of the full `320.6B` model to BF16/F16 would require `> 640 GB` RAM/disk.

We solved this by writing a custom C++ streaming in-flight requantizing GGUF merger (`src/export_lora_sharded_quant.cpp`, `src/append_moe_lora_to_gguf.py`, `src/merge_sharded_gguf_lora.py`, verified against exact PyTorch matmul to **`1.05e-09`** precision in `tests/test_moe_lora_math.py`):

1. **Precision-Matched Selective Baking:** Streams each shard of Unsloth's Dynamic 2.0 `UD-Q2_K_XL` GGUF (`102 GiB`) tensor-by-tensor.
   - All **`1,014`** high-precision (`Q5_K`, `Q6_K`, `Q8_0`) non-routed brainstem tensors — embeddings, 3 dense layers, 34 KDA linear-attention layers, 11 NoPE KPool-DSA attention layers, 42 shared experts, routers, and `lm_head` — are dequantized in RAM, merged with `Delta W_soup` in `FP32`, and re-quantized on the fly using Unsloth's official **`imatrix_unsloth.gguf_file`** importance matrix.
   - All **`288`** `IQ2_XS`/`IQ3_XXS` routed expert tensors are copied **bit-for-bit** (`±0 B` bloat, zero double-quantization drift).
2. **Result:** Complete 4-shard merge completes in **~6 minutes** on a single Colab A100 with zero extra disk footprint, preserving full `23.3 tok/s` single-stream (`~45 tok/s` `-np 4`) native `llama.cpp` speed while delivering **`84.72%`** Frontier accuracy and **`95.0%`** unseen OOD accuracy.

---

## 4. Honest Compression Ablations (Why We Shipped Unpruned `288E UD-Q2_K_XL`)

We systematically tested smaller native compression strategies on `GLM-5.3-Flash` under the identical Colab A100 harness to see if a smaller `< 80 GB` tier could match 30B–35B contenders without intelligence degradation:

1. **1.56-Bit `IQ1_S` (`Maya-XS`, `73 GB`, 288E):**
   - Collapsed AIME math to **`5.56%`** (`13.89%` loop rate). We verified unmodified Stock `Maya-XS IQ1_S` on AIME as a control and observed **`0/4 (0%)`**.
   - **Conclusion:** Sub-2-bit expert quantization breaks multi-step arithmetic precision on `GLM-5.3-Flash`. **Rejected.**
2. **50% `REAP50` Expert Pruning (`144E`, `78 GB`, `IQ3_M`):**
   - After fixing three upstream GGUF conversion bugs (`blk.*.ssm_a` sign inversion, missing `eot_token_id=154827`/`eom_token_id=154829`, and missing `swiglu_clamp_{exp,shexp}=10.0`), the underlying code-biased pruning mask still dropped critical chemistry/STEM experts (consistent with upstream paired benchmarks showing 44–72% token-cap loops on MMLU-Pro/GPQA). **Rejected.**
3. **33% Exact 2nd-Order `HOPE` Expert Pruning (`192E`, `70 GiB`, Bit-Exact GGUF Slice):**
   - To eliminate code-bias and re-quantization noise, we implemented a custom C++ `llama.cpp` `cb_eval` profiler (`hope_profile.cpp`) that computes the exact per-layer `288 × 288` weighted expert output Gram matrix over `24,576` leak-free balanced 5-domain calibration tokens (math, code, chemistry/physics/bio STEM, humanities, instruction/JSON), solves greedy 2nd-order optimal expert elimination with linear output compensation, and bit-exact slices the quantized GGUF blocks (`slice_hope_gguf.cpp`) with zero re-quantization.
   - Measured layer output reconstruction error was `mean_rel_output_err = 8.335%` (`max_rel_err = 29.794%`). The resulting `70 GiB` `192E` GGUF booted 100% inside 80 GB VRAM, but without multi-million-token continued pretraining, zero-shot 33% pruning dropped the Frontier probe to **`16.7% (2/12)`** and broke organic chemistry nomenclature. **Rejected.**
4. **Top-6 Expert Routing (`--override-kv glm5-next.expert_used_count=int:6`):**
   - Improved single-stream decode speed by `+11%` to `+22%` (`23.3 → 25.8 tok/s` code, `21.6 → 26.3 tok/s` reasoning), but dropped a 16-task Frontier probe to **`62.5% (10/16)`**. **Kept native Top-8 as default**; Top-6 documented only as an optional fast-chat toggle.

**Core Scientific Finding:** `GLM-5.3-Flash`'s 288 fine-grained routed experts have minimal zero-shot pruning redundancy. Keeping **all 288 experts** in `UD-Q2_K_XL` (`102 GiB`) reproduces full 320 GB FP8 Stock to two decimal places (`79.17% → 79.17%`), allowing our baked Anti-Overthinking RL Soup to lift local GGUF performance to **`84.72%`** Frontier and **`95.0%`** unseen OOD.

---

## 5. Anti-Benchmaxxing 92-Task Evaluation Protocol (`src/run_colab_showdown.py`)

Every contender in our showdown (`YardCat-1-Flash-288E-UD-Q2_K_XL`, `Stock GLM-5.3-Flash-UD-Q2_K_XL`, `Muse-Glimmer-1.5-30B-UD-Q4_K_XL`, `Qwen4-35B-A3B-UD-Q4_K_XL`, `Inkling-2-Mini-UD-Q4_K_XL`) was evaluated on the exact same Colab A100 machine and identical Python harness (`src/run_colab_showdown.py`):

- **72 Held-Out Frontier Tasks:** 18 AIME 2024+2025 math problems, 18 HumanEval+ algorithmic Python coding problems (live test execution), 18 GPQA-Diamond + 10-way MMLU-Pro STEM questions, and 18 Trivial Calibration tasks (testing whether the model avoids overthinking simple questions).
- **20 Unseen Out-of-Distribution (OOD) General Work Tasks:** Written after RL training completed and never seen by any checkpoint — 5 strict JSON/tool-calling schemas, 5 multi-constraint instruction-following tasks, 5 Python bug-fix debugging tasks, and 5 long-context needle/extraction tasks.
- **Metrics Reported:** Exact Accuracy, **OAA (Overthinking-Adjusted Accuracy) AUC** across thinking-token budgets, Mean Thinking Tokens, Repetition Loop Rate (`%`), and raw unedited JSON outputs archived in `benchmarks/`.
