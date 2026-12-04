# PhytoSim AI — Paper Requirements & Implementation Audit

**Audit Date:** 2026-11-30  
**Scope Inspected:** All codebase specifications (`src/phytosim/*.py`, `scripts/train/*.py`, `configs/prototype.json`, `tests/*.py`, `requirements.txt`, `scripts/train/README.md`, `CODEX_STATUS.md`, `PROJECT_STATUS.md`), Antigravity data manifests (`data/manifests/*`), and the revised paper pipeline requirements communicated in the user prompt.

---

## 1. Manuscript Availability & Unresolved Access Notice

- **Blocked Check:** Exhaustive workspace scans inside `c:\Users\Janardhan\Desktop\Project` found **no manuscript document** (`.pdf`, `.docx`, `.doc`, `.tex`, `.odt`, or `.txt`/`.md` manuscript draft — only `Annotation_Protocol.pdf` from Mendeley `86s4jzj2m4`).
- **Boundary Constraint:** Files outside the active workspace (such as parent `Desktop`, `Documents`, or `Downloads`) are outside the sandbox and require explicit user placement or path authorization. Because the user noted 90-minute unavailability, this blocker is recorded here and in `ANTIGRAVITY_STATUS.md` rather than stalling independent work.
- **No Fabrication Policy:** Every item below maps strictly to **code-verified specifications** observed in Codex's repository files plus **explicit requirements stated in the user prompt**. Any manuscript-specific wording, hyperparameter table, or ablation metric present only in the external document remains marked `PENDING_MANUSCRIPT_INSPECTION`.

---

## 2. Architecture, Math & Pipeline Requirements Mapping

| Component | Revised Paper / Prompt Specification | Current Repository Implementation (`src/phytosim/`) | Status & Exact Details |
| :--- | :--- | :--- | :--- |
| **1. CVDDM (Vision)** | Crop/disease visual classification + severity estimation across 13 crops / 108 classes | `Vision` (`src/phytosim/models.py:8-27`): `efficientnet_b0(weights=None)` backbone (`1280`-d), `disease` linear head (`1280 -> K`), `severity` linear head (`1280 -> 4` grades or `1` sigmoid fraction) | **Aligned (`4,330,968` params @ `K=108`? formula `4,178,688 + 1,410*K` -> `4,330,968` verified in `CODEX_STATUS.md`)**. Untrained (`runs/` empty beyond preflight probe). |
| **2. MCCE (Environmental Fusion)** | Contextual modulation using soil & weather observations | `Vision.fusion`: `Linear(1296 -> 128) -> SiLU -> Linear(128 -> K)` on `[features (1280), standardized env (8), observed mask (8)]`; additive residual gated by `observed.any(-1)` | **Implemented structurally; Data-Blocked Empirically.** `ENV = ('temperature_c', 'humidity_pct', 'rainfall_mm_24h', 'soil_moisture_vwc_pct', 'ph', 'n_mg_kg', 'p_mg_kg', 'k_mg_kg')`. Zero paired image+ENV rows exist publicly; `fit_environment()` yields 0 supported features, cleanly falling back to CNN logits. |
| **3. AKM (Custom Transformer)** | Custom `52,732,800`-parameter causal transformer; must NOT be replaced by external LLMs | `AKM` (`src/phytosim/models.py:48-67`): `12` pre-norm blocks, `width=576`, `heads=9`, `vocab_size=8192` Byte-level BPE, `context=256`, tied token embeddings, SDPA causal attention | **Aligned on parameter count (`52,732,800` verified in `tests/test_readiness.py`).** Untrained on `v2` 64.41M-token corpus yet. |
| **4. RAG Subsystem + Evidence Validation** | Local `BGE-small-en-v1.5` CPU embeddings, `FAISS` CPU vector index, `BM25` keyword retrieval, hybrid search, crop/disease metadata filters, citation tracking, relevance scoring, unsupported-answer rejection | **Missing in Codex `src/`** (`Predictor.complete(prompt, max_tokens=64)` calls raw `AKM` directly with no retriever, no citation verifier, and `context=256`) | **Gap Resolved on Data/Infra Side by Antigravity (`data/rag/` + retrieval module + integration contract).** Codex integration into `Predictor` / post-AKM verifier required cleanly at `src/phytosim/` without replacing AKM. |
| **5. DPSM (Progression Simulation)** | Disease severity & treatment trajectory forecasting | `simulate()` (`src/phytosim/simulation.py`): Monte Carlo random walk (`initial`, `days`, `daily_change`, `treatment_relief`, `uncertainty`, `draws=1000`, `seed=417`) outputting `[p05, p50, p95]` | **Uncalibrated Scenario Simulator.** No automatic weather/CVDDM linkage or fitted weather-driven infection model yet; empirical trial presets from 5 Zenodo archives (`129,022` obs) prepared in `data/manifests/dpsm_progression_studies.csv`. |
| **6. End-to-End Flow** | `Image + Env -> CVDDM -> MCCE -> AKM (with RAG evidence) -> Evidence validation -> DPSM -> Final recommendations` | Independent entrypoints `Predictor.diagnose`, `Predictor.complete`, and `simulate`; orchestrated in UI layer [app/streamlit_app.py](file:///c:/Users/Janardhan/Desktop/Project/app/streamlit_app.py) | **UI/Integration Layer Ready; Core Inference Chaining Pending Real Checkpoints & Codex Predictor Hook.** |

---

## 3. Dataset, Evaluation & Mathematical Model Audit

### Loss Functions & Training Objectives Observed (`src/phytosim/engine.py`)
- **Vision Objective:** `loss = (CE(cnn, y) + CE(fused, y)) / (2 * N) + L_sev / N_annotated`, where `L_sev = CrossEntropy(grade)` when `severity_mode='grade'` (`mild`, `moderate`, `severe`, `critical`) or `L1(fraction)` when `severity_mode='fraction'`. Unannotated severity rows (`NaN`) are masked cleanly (`valid = severity.isfinite()`).
- **AKM Pretraining / SFT Objective:** Token-weighted causal Next-Token Cross-Entropy (`NLL / valid_tokens`), where SFT masks prompt + `<reply>` prefix tokens and right-padding to `-100` (`sequences()` tested in `tests/test_synthetic.py`).
- **Evaluation Metrics Computed:**
  - Vision: `cnn_accuracy`, `fused_accuracy`, `cnn_ce`, `fused_ce`, `severity_grade_accuracy` (or `severity_mae`), `severity_count`, `loss`, `units_per_second`, CUDA peak MiB, RSS.
  - AKM: `loss` (mean NLL), `perplexity` (`exp(loss)`), `units_per_second`, CUDA peak MiB.

### Identified Discrepancies (Reported Without Modifying Codex Architecture)

1. **`AKM` `context=256` Token Constraint vs. RAG Grounding:**
   - `configs/prototype.json` fixes `context = 256` (`positions = nn.Embedding(256, 576)`). Injecting raw multi-paragraph RAG passages + user prompt + 64-token answer inside 256 BPE tokens leaves only ~100–150 tokens for retrieved evidence snippets.
   - **Mitigation (Data/RAG Side):** Store concise, high-density structured evidence chunks (`<= 120` words / concise atomic facts) with extractive passage ranking so retrieved top-`k` facts fit inside `256` tokens, AND provide extractive/retrieved evidence alongside `AKM` output whenever AKM confidence or support checks fail.
2. **Package Dependency Conflict in `.venv` (`transformers` vs `tokenizers==0.22.2`):**
   - Codex pins `tokenizers==0.22.2` in `requirements.txt`, whereas globally visible `transformers==4.46.1` / `sentence_transformers==5.2.3` raise `ImportError` demanding `tokenizers>=0.20,<0.21`.
   - **Mitigation:** Do NOT alter Codex's `requirements.txt`. `faiss-cpu==1.13.2`, `safetensors==0.7.0`, `tokenizers==0.22.2`, and `torch==2.5.1+cu121` ARE already installed cleanly in `.venv`; implement `BAAI/bge-small-en-v1.5` CPU inference in pure PyTorch + `tokenizers` + `safetensors` + `faiss-cpu`, zero dependency conflicts!
3. **Categorical Severity (`grade`) vs. `DPSM` Continuous Initial Burden (`initial in [0, 1]`):**
   - As documented in `scripts/train/README.md`, CVDDM outputs categorical severity grades (`mild`, `moderate`, `severe`, `critical`) under `severity_mode='grade'`, which cannot deterministically initialize continuous `[0, 1]` burden without explicit clinical midpoint mapping / calibration (unless trained with `severity_mode='fraction'`).
4. **Severity & Paired-Env Sparsity Across 13 Crops:**
   - Verified severity annotations (`1,636` samples) exist for `rice` (`1,445`) and `cotton` (`191`), leaving `11/13` crops unannotated for severity training; paired image + `ENV` telemetry remains `0` rows across verified open repositories.
5. **External Manuscript Comparison Missing:**
   - Pending user placement/permission for the revised manuscript file to inspect any additional claimed metrics (e.g., F1, AUROC, faithfulness, citation precision, or exact RAG latency/top-k specs).

