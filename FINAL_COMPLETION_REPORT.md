# PhytoSim AI — Final Completion Report

**Project:** PhytoSim AI — Plant Disease Intelligence and Prediction Using Multimodal Transformers  
**Main Application Directory:** `C:\Users\Janardhan\Desktop\Project\PhytoSim-AI`  
**Hardware:** Intel Core i7-14700HX · NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) · 16 GB RAM · Windows  
**Date:** 2026-12-04

---

## 1. Consolidated Architecture & Assets
- **Application (`app/`, `backend/`, `src/`, `models/`):** Self-contained Next.js (35 static pages) + FastAPI + SQLite (`fieldwork.sqlite`, `ag_kg.sqlite`) + `PaperCVDDM` (`models/cvddm/best.pt`, `382.44 MB`) + `BayesianMCCE` + `ContextMarkovDPSM` (with `persistence_fallback`) + `qwen2.5-1.5b-instruct-q4_k_m.gguf` (Apache 2.0).
- **Research Consolidation:** `training/` (312 scripts, 3 configs), `baselines/` (8 baseline metrics/probes + SHA256 index in `baseline_weights_index.json`), `datasets/manifests/` (25 files), `knowledge/` (`ag_kg.sqlite`, `rag_v4/`, `rag/`), `reports/research/` (53 files), `archives/akm/` (200 files).
- **Disk Storage Note:** `C:\` had `10.82 GB` free; multi-GB raw datasets (`data/`) and baseline/LoRA `.pt` checkpoints (`runs/`, ~7.2 GB) are preserved in-place in `C:\Users\Janardhan\Desktop\Project` and indexed by path & SHA256 rather than duplicated. `Frameforge` and `DiscoveryLab` remain separate.

## 2. Agricultural Intelligence & Low-Memory Support
- **SQLite Knowledge Graph (`backend/ag_kg.py` -> `knowledge/ag_kg.sqlite`):** `6,425` documents, `853` entities, `2,170` typed relations across all 13 crops and 108 classes + curated agronomy/NPK/irrigation/Indian seasonal guides.
- **SLM Selection Note:** `Qwen3.5-2B-Q4_K_M.gguf` and `Qwen3-0.6B-Q8_0.gguf` failed to load in `llama-cpp-python==0.3.4` (`qwen35`/`qwen3` GGUF architectures unsupported by that runtime). We adopted the documented Apache 2.0 alternative **`Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`qwen2.5-1.5b-instruct-q4_k_m.gguf`)**, which loads cleanly on CUDA and CPU.
- **Adaptive Profiles (`backend/akm_engine.py`):** `4gb` (`n_ctx=1024`, sequential unload + deterministic KG fallback), `6gb` (`n_ctx=1536`), `8_12gb` (`n_ctx=2048`), `16gb_plus` (`n_ctx=4096`, full GPU offload).
- **Comparative Evaluation (`reports/ag_intelligence_eval.json`, 8 independent questions):**
  - `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`no_rag`): `kw_acc=0.531`, `816.1 ms`, `117.6 tok/s`, `RAM=1692.6 MB`
  - `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`existing_rag`): `kw_acc=0.354`, `529.4 ms`, `110.1 tok/s`, `RAM=1697.9 MB`
  - `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`hybrid_kg`): `kw_acc=0.635`, `638.4 ms`, `100.0 tok/s`, `RAM=1704.9 MB` (**+10.4% over `no_rag`, +28.1% over `existing_rag`**)

## 3. Exact Verified Test Results (0 Failures)
- **`RUN_TESTS.bat` (`.venv_gpu`, RTX 4050):** `54 passed, 1 skipped in 25.66s` (`1 skipped` = CPU-only boundary check in `.venv_gpu`).
- **CPU-Only `.venv` (`PHYTOSIM_DISABLE_LLM=1`, `PHYTOSIM_REQUIRE_CPU_ONLY=1`):** `50 passed, 5 skipped in 12.27s`.
- **Frontend Build (`npm run build`):** `35/35` static pages generated cleanly.
- **Playwright Browser E2E (`npx playwright test`):** `4 passed (17.0s)` with live `/api/chat/{id}/stream -> 200 OK` and `/api/pipeline/diagnose -> 200 OK`.

## 4. Remaining Limitations (Disclosed)
1. **Severity Estimation:** Experimental severity improvement (`68.27% -> 70.28%` diseased-only) was statistically inconclusive; stage-0 predictions on diseased leaves are explicitly flagged `severity_reliable=false`.
2. **MCCE & DPSM:** MCCE remains probable contributing-factor analysis; DPSM surfaces `persistence_fallback` because fitted Markov underperformed persistence (`0.0623/0.0535` vs `0.0459/0.0200`).
3. **SLM Inline Citations:** In `eval_ag_intelligence.py`, `qwen2.5-1.5b-instruct-q4_k_m` achieved `0.635` keyword accuracy with `hybrid_kg` but did not reliably emit `[doc_id]` inline brackets (`cite=0.000` in raw text); verified `citations` are attached deterministically in the API/UI alongside the model response.
4. **Startup:** Double-click `START_PHYTOSIM.bat` inside `PhytoSim-AI` (or run `RUN_TESTS.bat`). Set `PHYTOSIM_DISABLE_LLM=1` for strict non-LLM mode or `PHYTOSIM_MEMORY_PROFILE=4gb` on 4 GB devices.
