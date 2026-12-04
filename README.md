# PhytoSim AI — Plant Disease Intelligence and Prediction Using Multimodal Transformers

PhytoSim AI is an end-to-end, offline-capable agricultural intelligence platform combining multimodal computer vision (`PaperCVDDM`), Bayesian probable cause attribution (`BayesianMCCE`), disease progression simulation (`ContextMarkovDPSM` + persistence baseline), deterministic treatment retrieval, and a hybrid SQLite Agricultural Knowledge Graph (`ag_kg.sqlite`) paired with a local quantized small language model (`Qwen2.5-1.5B-Instruct` Q4_K_M).

---

## Architecture

```text
Plant Leaf Image + Environmental/Soil Inputs
   │
   ├──► PaperCVDDM (EfficientNet-B3 + 6-Layer Transformer, 108 classes / 13 crops)
   │       ├──► Disease Classification + Top-3 + Confidence / Abstention
   │       └──► 5-Stage CORAL Severity (0–4) + Reliability Flag
   │
   ├──► ValidatedEnvVector (Physical Bounds, Zero Fabrication on Missing Fields)
   │
   ├──► BayesianMCCE (7 Probable Contributing Hypotheses, observed_mask)
   │
   ├──► Deterministic Treatment & Prevention Engine (646 Refs / 114 Catalog Pairs)
   │
   ├──► ContextMarkovDPSM + Persistence Fallback (14–365 Day Scenarios + 95% CI)
   │
   └──► Hybrid Agricultural Intelligence (ag_kg.sqlite + Qwen2.5-1.5B-Instruct Q4_K_M)
           └──► Next.js 35-Page UI + FastAPI + SQLite History + CSV/JSON/PDF Exports
```

---

## Key Modules
- **Vision & Severity (`src/phytosim_v4/cvddm_infer.py`, `src/phytosim_v2/cvddm.py`):** 108-class disease classifier across 13 crops (`94.5209%` archived test accuracy, `94.4977%` reproduced, `85.8031%` macro-F1 on `12,940` held-out images) with 5-stage CORAL severity and explicit `severity_reliable` flagging.
- **Probable Cause Attribution (`src/phytosim_v2/mcce.py`):** Computes 7 normalized probable causal posteriors conditioned on visual priors and `observed_mask`-gated environmental measurements.
- **Disease Progression (`src/phytosim_v2/dpsm.py`):** 5-state tridiagonal Markov projection across 5 intervention scenarios with 95% uncertainty bands and automatic `persistence_fallback` disclosure.
- **Environmental & Treatment Engines (`backend/services.py`, `backend/treatment.py`):** Enforces physical bounds (`HTTP 422` on invalid/NaN/bool inputs) and retrieves verified management guidance without fabricating pesticide dosages or efficacy percentages.
- **Hybrid Agricultural Knowledge Engine (`backend/ag_kg.py`, `backend/akm_engine.py`):** Disk-backed SQLite Knowledge Graph (`ag_kg.sqlite`: `6,425` docs, `853` entities, `2,170` relations) + FTS5 BM25 + Evidence Packet builder + adaptive low-memory profiles (`4gb`, `6gb`, `8_12gb`, `16gb_plus`) with automatic non-LLM fallback (`PHYTOSIM_DISABLE_LLM=1`).

---

## Supported Crops & Diseases (13 Crops / 108 Trained Vision Classes)
- **Crops:** Apple, Chilli, Corn, Cotton, Grape, Groundnut, Orange, Peach, Potato, Rice, Soybean, Strawberry, Tomato.
- **Coverage Note:** `108` (crop, disease) pairs are trained in `PaperCVDDM`; `6` additional catalog pairs (`114` total) are supported via deterministic knowledge and treatment retrieval (`/api/catalog`).

---

## Application Screenshots

| Dashboard | Diagnosis Pipeline | Model Health Registry |
|---|---|---|
| ![Dashboard](review_readiness/screenshots/dashboard.png) | ![Diagnosis Pipeline](review_readiness/screenshots/diagnosis_pipeline.png) | ![Model Health](review_readiness/screenshots/models_health.png) |

---

## Installation & Quick Start

### Prerequisites
- Python `3.11+`, Node.js `20+`
- Optional: NVIDIA GPU with CUDA 12.1 (verified on RTX 4050 6 GB VRAM)

### One-Click Windows Setup & Launch
1. Run **`SETUP.bat`** (auto-detects NVIDIA GPU or CPU fallback, creates `.venv_gpu` or `.venv`, installs dependencies, builds Next.js `out/`, builds `knowledge/ag_kg.sqlite`, and downloads verified models).
2. Run **`DOWNLOAD_MODELS.bat`** anytime to fetch or verify models:
   - Vision weights (`best.pt`, `severity_experimental.pt`) from [GitHub Release v1.0.0](https://github.com/rjanardhan005-netizen/Janadhan-Team/releases/tag/v1.0.0)
   - External SLM (`qwen2.5-1.5b-instruct-q4_k_m.gguf`) from [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf)
3. Run **`START_PHYTOSIM.bat`** to launch the backend and UI, or **`RUN_TESTS.bat`** to run automated tests.

---

## Hardware & Low-Memory Profiles (`PHYTOSIM_MEMORY_PROFILE`)
| Profile | Target RAM | Context / Offload | Notes |
|---|---|---|---|
| `4gb` | 4 GB | `n_ctx=1024`, CPU, sequential unload | Falls back to Deterministic KG if RAM is tight |
| `6gb` | 6 GB | `n_ctx=1536`, partial GPU (`12` layers) | Compact quantized inference |
| `8_12gb` | 8–12 GB | `n_ctx=2048`, `20` GPU layers | Standard hybrid retrieval |
| `16gb_plus` | 16+ GB | `n_ctx=4096`, full GPU (`-1` layers) | Verified at `100.0 tok/s` on RTX 4050 |

---

## Datasets, Training & Baselines
- **Processed Records:** `94,072` image records; `12,940` held-out test images (`datasets/manifests/`).
- **Training Code:** Complete training and preprocessing scripts in `training/scripts/` (`312` files) and `training/configs/`.
- **8 Vision Baselines (`baselines/`):** AlexNet, DenseNet-121, EfficientNet-B3, MobileNetV3, ResNet-50, Swin-Tiny, VGG16, ViT-B/16 (`baselines/baseline_comparison.json`).
- **Model Attribution:** `Qwen2.5-1.5B-Instruct` (Apache 2.0) is an external pretrained model by Qwen/Alibaba Cloud used solely as a grounded natural-language layer over verified knowledge. Our prior custom ~50M AKM and fine-tuned `Qwen3-0.6B` experiments are archived separately in `archives/akm/`.

---

## API Overview
- `GET /api/health` — Live per-engine availability (`cvddm`, `mcce`, `dpsm`, `treatment`, `env`, `akm`).
- `POST /api/pipeline/diagnose` — Unified non-LLM Image + Env -> CVDDM -> MCCE -> Treatment -> DPSM pipeline.
- `POST /api/gateway` — Component inference gateway (`CVDDM`, `MCCE`, `DPSM`, `AKM`).
- `POST /api/chat/{id}` & `POST /api/chat/{id}/stream` — Hybrid KG + `Qwen2.5-1.5B-Instruct` streaming assistant with citations and non-LLM fallback.
- `GET /api/history`, `GET /api/export/{collection}/{json|csv|pdf}` — Diagnosis persistence and exports.

---

## Known Scientific Limitations
1. **Severity Estimation:** Experimental severity tuning moved diseased-only accuracy from `68.27%` to `70.28%`, which was statistically inconclusive and does **not** establish generalization across all 13 crops. Stage-0 predictions on diseased leaves are explicitly flagged `severity_reliable=false`.
2. **MCCE:** Outputs represent probable contributing hypotheses, not confirmed laboratory causation.
3. **DPSM:** Fitted `ContextMarkovDPSM` (`RMSE 0.0623 / 0.0535`) underperformed the naive persistence baseline (`RMSE 0.0459 / 0.0200`) on Corteva potato late blight; `persistence_fallback` is surfaced as `recommended_mode`.
4. **Knowledge Coverage:** Expanding textual agricultural knowledge does not expand vision classification beyond the 108 trained classes.

---

## Licensing & Credits
- **Application Code:** Dual-licensed under MIT and Apache 2.0 (`LICENSE-MIT`, `LICENSE-APACHE`).
- **External Models & Sources:** `Qwen2.5-1.5B-Instruct` (Apache 2.0); agricultural sources attributed in `knowledge/rag/source_registry.json` (UC IPM, Europe PMC, Clemson HGIC, Cornell, CGIAR IRRI, FAO, Zenodo).
- **Team:** Janardhan Team — PhytoSim AI Research & Engineering.
