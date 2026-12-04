# PhytoSim AI — College Review Panel Guide

**Project Title:** PhytoSim AI — Plant Disease Intelligence and Prediction Using Multimodal Transformers  
**Main Application Directory:** `C:\Users\Janardhan\Desktop\Project\PhytoSim-AI`  
**Original Research Workspace (Preserved):** `C:\Users\Janardhan\Desktop\Project`  
**Hardware:** Intel Core i7-14700HX · NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) · 16 GB RAM · Windows

---

## 1. Quick-Start Demonstration
1. Double-click **`START_PHYTOSIM.bat`** inside `PhytoSim-AI` (auto-selects `.venv_gpu` when available, validates `models/cvddm/best.pt`, starts FastAPI + Next.js static UI).
2. Run full automated verification via **`RUN_TESTS.bat`**.
3. Independent QA & review reports are in **`LOCAL_VERIFICATION_REPORT.md`** and **`review_readiness/`**.

---

## 2. Where to Find Every Research & Application Artifact

| Artifact Category | Location Inside `PhytoSim-AI` | Notes / External Preservation |
|---|---|---|
| **Frontend (Next.js, 35 pages)** | `app/` (`pipeline.tsx`, `workflows.tsx`, `client.tsx`, `views.ts`) | Built into `out/` via `npm run build` |
| **Backend (FastAPI + Engines)** | `backend/` (`main.py`, `gateway.py`, `ag_kg.py`, `akm_engine.py`, `services.py`, `treatment.py`, `contracts.py`, `db.py`) | Supports both LLM-enabled and `PHYTOSIM_DISABLE_LLM=1` modes |
| **Core Model Code (CVDDM, MCCE, DPSM)** | `src/phytosim_v4/cvddm_infer.py`, `src/phytosim_v2/{cvddm.py,mcce.py,dpsm.py,losses.py,augmentations.py}` | Self-contained, zero parent-dir dependencies |
| **Trained Production Vision Weights** | `models/cvddm/best.pt` (`382.44 MB`), `classes.json`, `config.json`, `eval-test-two-track.json` | 108 classes / 13 crops (`94.5209%` archived, `94.4977%` reproduced) |
| **Agricultural Language Model (SLM)** | `models/akm/` (`Qwen3.5-2B-Q4_K_M.gguf`) | Apache 2.0 external post-trained model + adaptive 4/6/8-12/16+ GB profiles |
| **8 Vision Baseline Comparisons** | `baselines/` (`baseline_comparison.json`, `baseline_weights_index.json`, `done.json`, `probe_*.json`) | Full 4.03 GB `.pt` weights preserved & SHA256-indexed at parent `runs/received/DINO/PhytoSim-Baselines-01/` |
| **Original Training & Preprocessing Code** | `training/scripts/` (312 files: `data/`, `train/`, `train_v2/`, `v4/`) & `training/configs/` | Complete source code preserved |
| **Datasets, Splits & 26 Audit Samples** | `datasets/manifests/` (25 manifest/split files) & `research/samples/` (26 real test images across 13 crops) | Full 92.92 GiB raw/processed images preserved in parent `data/` (not duplicated due to 10.82 GB free disk space) |
| **Agricultural Knowledge & Hybrid KG** | `knowledge/ag_kg.sqlite` (6,425 docs, 853 entities, 2,170 relations), `knowledge/rag_v4/` (FAISS 384-d + SQLite), `knowledge/rag/` (2,925 docs), `resources/references.json` (646 refs) | Disk-backed SQLite + FTS5 BM25 + KG triples |
| **Unsuccessful AKM & Qwen3-0.6B Archives** | `archives/akm/` (200 logs, eval reports, leakage audits, configs) | Preserved transparently with failure disclosures |
| **Research Reports & Audits** | `reports/research/` (53 files) & `review_readiness/` | Historical + reproduced metrics |
| **Automated Tests & E2E** | `tests/` & `e2e/` (`application.spec.ts`, `field.spec.ts`, `pipeline.spec.ts`) | CPU-only, GPU, and Playwright Chromium suites |
| **Unrelated Projects (Kept Separate)** | `C:\Users\Janardhan\Desktop\Project\Frameforge` & `DiscoveryLab` | Confirmed independent; excluded from `PhytoSim-AI` |

---

## 3. Honest Scientific Limitations Disclosed to Reviewers
1. **Severity Estimation:** Experimental severity improvement moved diseased-only accuracy from `68.27%` to `70.28%` (statistically inconclusive; does not generalize across all crops). Unreliable stage-0 predictions on diseased leaves are explicitly flagged (`severity_reliable=false`).
2. **MCCE Cause Analysis:** Outputs are *probable contributing hypotheses* conditioned on visual priors and observed environmental fields — not confirmed laboratory causation.
3. **DPSM Progression:** Fitted `ContextMarkovDPSM` (`RMSE 0.0623 / 0.0535`) underperformed the naive persistence baseline (`RMSE 0.0459 / 0.0200`) on Corteva potato late blight; `persistence_fallback` is surfaced as `recommended_mode`.
4. **Prior Custom AKM / Qwen3-0.6B:** Custom ~50M AKM and fine-tuned Qwen3-0.6B did not reach required reasoning/factual reliability and are archived in `archives/akm/`. The application uses external `Qwen3.5-2B` (Apache 2.0) strictly as a grounded natural-language reasoning layer over verified `ag_kg.sqlite` evidence.
