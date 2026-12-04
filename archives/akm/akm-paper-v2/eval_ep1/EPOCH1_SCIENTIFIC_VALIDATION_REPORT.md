# PhytoSim AI — AKM v2 First-Epoch Scientific Validation & Decision Report

**Evaluated Checkpoint:** [best.pt](file:///c:/Users/Janardhan/Desktop/Project/runs/akm-paper-v2/best.pt) (`1,279.97 MiB`, Epoch `1`, Step `66,233`, `537,137,821` tokens)  
**Extracted Weights-Only Inference Checkpoint:** [model_ep1_weights_only.pt](file:///c:/Users/Janardhan/Desktop/Project/runs/akm-paper-v2/eval_ep1/model_ep1_weights_only.pt) (`426.66 MiB`, `111,823,872` params, `0` NaNs, `0` Infs)  
**Forensic & Inference Artifacts:** [forensic_report.json](file:///c:/Users/Janardhan/Desktop/Project/runs/akm-paper-v2/eval_ep1/forensic_report.json) | [inference_outputs.json](file:///c:/Users/Janardhan/Desktop/Project/runs/akm-paper-v2/eval_ep1/inference_outputs.json)

---

## 1. Checkpoint & Weight Inspection (Task 1)
- **Integrity:** Verified intact `model`, `optimizer`, `scheduler`, `config`, `epoch=1`, `global_step=66,233`, `total_tokens_done=537,137,821`, `best_val_loss=9.268957` (`val_ppl=10,603.69`).
- **Parameters & Tokenizer:** `111,823,872` `float32` parameters; `tokenizer_v3_16384.json` (`16,384` vocab, `<pad>, <bos>, <eos>, <reply>`).
- **NaN/Inf Check:** `0` NaNs and `0` Infs across all tensors.
- **Weight Distribution Anomaly:**
  - Healthy layers (`tokens.weight`, `encoder.0.self_attn.q_proj`, `decoder.0.self_attn.q_proj`, `decoder.5.ffn.3`): `std ≈ 0.0245–0.0332`, `abs_max <= 0.175`.
  - **Anomalous layer:** `decoder.0.cross_attn.q_proj.weight` expanded to **`std = 0.238434`** (`7.3×` normal, `[-0.3854, +0.3847]`), and `enc_norm.weight` drifted to **`mean = 1.2412`** (`max = 1.3728`).

---

## 2. Root-Cause Forensics of `4.92B–1.48T` Gradient Norm & Loss Regression (Task 2)
Full inspection of `66,793` steps in `metrics_steps.jsonl` plus a controlled CPU FP32 vs BF16 backward comparison proved:
1. **Genuine Early Learning (Steps `1 -> 1,954`):** `train_loss` dropped cleanly from `9.80426` (`gn = 6.34`) to **`5.02532`** (`ma_loss = 5.26374`, `gn = 3.1111`) at `15.17M` tokens.
2. **Progressive Divergence (Steps `2,338 -> 66,793`):**
   - `grad_norm > 20` at step `2,338` (`23.36`) -> `> 100` at `3,023` (`127.12`) -> `> 1e4` at `6,206` (`10,944.5`) -> `> 1e6` at `12,111` (`1.38M`) -> `> 1e9` at `17,915` (`1.12B`) -> peak **`1,476,086,464,512` (`1.48T`)** at step `66,301`.
   - Simultaneously, `train_loss` regressed from `5.025` -> `7.40` (step `10k`) -> `8.63` (step `43k`) -> `9.222` (step `66,793`), approaching random-uniform cross-entropy `ln(16384) = 9.704`.
3. **Controlled CPU Proof (`task-1891`):** On the exact same real `pretrain_val.jsonl` padded batch (`(12, 167)` / `(12, 168)`):
   - **`fp32`:** `loss = 9.2918`, **`gn = 116.85`**
   - **`bf16`:** `loss = 9.2706`, **`gn = 2,368.92` (`20.3×` larger gradient norm solely from `bfloat16` 7-bit mantissa precision!)**
4. **Why `clip_grad_norm_(1.0)` Did Not Save Training:** `clip_grad_norm_` is called in the right order (before `opt.step()`) and reports the true pre-clip L2 norm (not a logging bug). However, once `decoder.0.cross_attn` / `enc_norm` exploded to `10^9–10^12`, global norm clipping scaled ALL healthy layers' gradients down by `10^-9` (underflowing updates to zero) while AdamW's scale-invariant `m / sqrt(v)` step kept moving the exploding layers at `lr = 1e-4` without QK-Norm or residual output scaling.
5. **Objective & Masking Audit:** Disjoint prefix-to-continuation packing, `src_mask`, `tgt_in` BOS shifting, `ignore_index=-100`, `verify_no_encdec_target_leakage`, and `/ accum` loss normalization are all mathematically correct (confirmed by `9.80 -> 5.03` initial learning).

---

## 3. CPU Inference & Scientific Evaluation (Tasks 3–5)
Evaluated `model_ep1_weights_only.pt` on CPU (`2` threads, `CUDA_VISIBLE_DEVICES=""`) across **greedy**, **temperature sampling (`T=0.8, top_k=40`)**, **beam search (`width=3`)**, **all 20 agricultural prompts**, and **5 pretraining-aligned prefix continuations**:
- **Greedy & Beam (`width=3`) Collapse:** `100%` collapsed to repeating `" the "` (`greedy_avg_distinct1 = 0.0208`, `greedy_avg_trigram_rep = 0.9783`, `agri_term_hits = 0.0`).
- **Temperature Sampling (`T=0.8`):** High lexical diversity (`sample_avg_distinct1 = 0.8527`, `trigram_rep = 0.0020`) but **unigram frequency word salad** (`"isagfieldisimentind3ch the theisean alsoits..."`), yielding **`0.0` agricultural term hits** and **`0.0` prompt keyword overlap** across all 20 prompts and all 5 pretraining continuations.
- **Root Cause Distinction:** This is a **pretraining collapse/divergence failure** (un-learning back to `val_ppl = 10,603.69` after step `2,338`), **not** merely an SFT instruction-formatting gap (proven by identical `" the "` / unigram failure on pretraining-aligned `pretrain_val.jsonl` prefix continuations).

---

## 4. Prepared Conversational SFT v2 Workspace (Task 6 — Not Launched)
- **Dataset Prepared ([data/processed/sft_v2/](file:///c:/Users/Janardhan/Desktop/Project/data/processed/sft_v2)):** `train = 31,391` (`28,466` QA + `2,925` multi-turn `108`-class diagnostic RAG conversations), `val = 2,710`, `eval = 2,711`, `0` duplicates, full source/license attribution (`sft_v2_stats.json`).
- **Scripts & Portable Package:** [prepare_sft_v2.py](file:///c:/Users/Janardhan/Desktop/Project/scripts/train_v2/prepare_sft_v2.py), [train_sft_v2.py](file:///c:/Users/Janardhan/Desktop/Project/scripts/train_v2/train_sft_v2.py), [eval_sft_v2.py](file:///c:/Users/Janardhan/Desktop/Project/scripts/train_v2/eval_sft_v2.py), and [PhytoSim-SFT-v2-01](file:///c:/Users/Janardhan/Desktop/Project/runs/packages/PhytoSim-SFT-v2-01) (`11` files, verified CPU encoding `SFT_V2_ENCODE_OK pairs= 20`).

---

## 5. Executive Answers to Decision Questions 1–8 (Task 7)
1. **Has AKM v2 genuinely learned after Epoch 1?** **Temporarily yes (steps `1..1,954`, `loss 9.80 -> 5.03`), then collapsed (`loss -> 9.27`) due to unclipped pre-norm explosion.**
2. **Is the training objective implemented correctly?** **Yes** (disjoint `src/tgt`, causal masks, `-100` padding, zero target leakage verified).
3. **Is the `4.92B–32.5B` gradient norm dangerous or a logging bug?** **Real and dangerous numerical instability** (`decoder.0.cross_attn` + BF16 `20.3×` gradient amplification).
4. **Can it generate meaningful agricultural text?** **No** at Epoch 1 (`0.0` agricultural terms, `" the "` argmax collapse).
5. **Is Epoch 1 `best.pt` suitable for SFT?** **No.**
6. **Should we continue the existing 8-epoch run unmodified?** **No** — continuing Epoch 2–8 with `gn > 1e10` and `val_loss = 9.27` wastes ~3.5 days of RTX 4050 compute. **(Awaiting explicit user approval to stop active PID `39624` and apply fixes.)**
7. **Necessary fixes before relaunching `111.82M` AKM v2:**
   - Add **QK-Norm** in `RoPEAttention` + **residual projection scaling (`0.02 / sqrt(2 * L)`)** in `PaperEncoderDecoderAKM`.
   - Lower peak LR (`5e-5`), increase warmup (`2,000` steps), and add **gradient-spike step skipping** (`if gn > 100.0: opt.zero_grad(); continue`).
   - Run attention/cross-entropy in FP32 or stabilized BF16 with QK-Norm.
8. **Can we achieve a functional prototype by December 2?** **Yes via two paths:**
   - **Immediate Ready Baseline:** `runs/akm-freeze01` (`52.73M` AKM, `test_PPL = 1.7519`, **`BERTScore-F1 = 0.7855`, `ROUGE-L = 0.4598`**) + `108/108` Hybrid RAG is already functional today.
   - **Stabilized `111.82M` Enc-Dec (Recommended if approved):** Restart with QK-Norm + residual init + `lr=5e-5` + spike-skip (`~12–16h` for 1–2 stable epochs -> `SFT v2` in `~30 min`).

---

## Reproducible Evaluation Commands (CPU-Only)
```powershell
$env:CUDA_VISIBLE_DEVICES=""
.\.venv\Scripts\python.exe runs/akm-paper-v2/eval_ep1/forensic_audit.py
.\.venv\Scripts\python.exe runs/akm-paper-v2/eval_ep1/run_cpu_inference_eval.py
.\.venv\Scripts\python.exe scripts/train_v2/prepare_sft_v2.py
.\.venv\Scripts\python.exe scripts/train_v2/package_sft_v2.py
```
