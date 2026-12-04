# PhytoSim AI — Final Project Status

**Project:** PhytoSim AI — Plant Disease Intelligence and Prediction Using Multimodal Transformers  
**Main Application Directory:** `C:\Users\Janardhan\Desktop\Project\PhytoSim-AI`  
**Status:** Complete, Self-Contained, and Verified on Primary Laptop (RTX 4050 6 GB, 16 GB RAM)

## 1. Operational Modules
- **CVDDM Vision & Severity (`models/cvddm/best.pt`, `src/phytosim_v4/cvddm_infer.py`):** 108 disease classes across 13 crops (`94.5209%` archived, `94.4977%` reproduced, `26/26` on local audit samples). Stage-0 CORAL predictions on diseased leaves are transparently flagged `severity_reliable=false`.
- **MCCE Probable Cause Analysis (`src/phytosim_v2/mcce.py`):** 7 causal posteriors with `observed_mask` missingness handling; explicitly labeled as probable hypotheses rather than confirmed causation.
- **DPSM Disease Progression (`src/phytosim_v2/dpsm.py`):** 5-state ContextMarkovDPSM + `persistence_fallback` (`recommended_mode`) with honest Corteva persistence-baseline disclosure.
- **Environmental & Treatment Engines (`backend/services.py`, `backend/treatment.py`):** Physical-bounds validation (`422` on invalid/NaN/bool) and deterministic management retrieval across 646 references / 114 catalog pairs (`dosages_generated=false`).
- **Hybrid Agricultural Intelligence (`backend/ag_kg.py`, `backend/akm_engine.py`):** Disk-backed SQLite Knowledge Graph (`6,425` docs, `853` entities, `2,170` relations) + FTS5 BM25 + adaptive low-memory profiles (`4gb`, `6gb`, `8_12gb`, `16gb_plus`) + local `Qwen3.5-2B-Q4_K_M.gguf` (Apache 2.0) with automatic deterministic KG fallback when `PHYTOSIM_DISABLE_LLM=1`.
- **Web Application (`app/`, `backend/main.py`):** 35 Next.js static pages, SQLite persistence, diagnosis history, CSV/JSON/PDF exports, SSE streaming `/api/chat/{id}/stream`, and one-click `START_PHYTOSIM.bat` / `RUN_TESTS.bat` / `SETUP.bat`.

## 2. Research Consolidation & Preservation
- Consolidated `training/` (312 scripts + 3 configs), `baselines/` (8 baseline metrics/probes + SHA256 index), `datasets/manifests/` (25 files), `knowledge/` (`ag_kg.sqlite`, `rag_v4/`, `rag/`), `reports/research/` (53 files), and `archives/akm/` (200 files).
- Preserved original multi-GB raw datasets (`data/`) and baseline/LoRA weights (`runs/`) in `C:\Users\Janardhan\Desktop\Project` without duplication due to 10.82 GB free disk space.
- `Frameforge` and `DiscoveryLab` remain strictly separate.
