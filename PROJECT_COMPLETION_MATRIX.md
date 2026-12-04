# PhytoSim AI — Project Completion Matrix

| Area | Component | Status | Verification Evidence |
|---|---|---|---|
| **Vision** | PaperCVDDM (108 classes / 13 crops) | **Complete** | `94.5209%` archived, `94.4977%` reproduced, `26/26` local RTX 4050 samples |
| **Severity** | 5-Stage CORAL + Reliability Flag | **Complete (with limitation)** | `severity_level == severity_stage`; `68.27% -> 70.28%` experimental; `severity_reliable=false` flagged |
| **Baselines** | 8 Vision Architectures | **Complete** | Metrics/configs in `baselines/`; `.pt` hashes in `baselines/baseline_weights_index.json` |
| **Causal** | BayesianMCCE | **Complete (hypothesis)** | 7 posteriors summing to 1.0, `observed_mask` missingness |
| **Progression** | ContextMarkovDPSM + Persistence Fallback | **Complete (caveat)** | `persistence_fallback` surfaced as `recommended_mode` |
| **Environment** | ValidatedEnvVector | **Complete** | Physical bounds + zero fabrication (`422` on invalid) |
| **Treatment** | Deterministic Catalog Retrieval | **Complete** | 646 refs / 13 crops / 114 pairs; `dosages_generated=false` |
| **Knowledge Graph** | SQLite KG + FTS5 (`ag_kg.sqlite`) | **Complete** | `6,425` docs, `853` entities, `2,170` relations |
| **Local SLM (AKM)** | `Qwen3.5-2B-Q4_K_M.gguf` + 4/6/8-12/16+ GB Profiles | **Complete** | Embedded `llama-cpp-python` + `/api/chat/{id}/stream` + non-LLM fallback |
| **Frontend & E2E** | Next.js (35 pages) + Playwright | **Complete** | `npm run build` 35/35; Playwright Chromium E2E |
| **Non-LLM Fallback** | `PHYTOSIM_DISABLE_LLM=1` / CPU `.venv` | **Complete** | `50 passed, 5 skipped` in CPU `.venv` |
