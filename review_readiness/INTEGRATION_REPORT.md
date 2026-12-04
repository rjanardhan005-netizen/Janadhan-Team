# PhytoSim-AI — End-to-End Integration Report

**Target Application:** `C:\Users\Janardhan\Desktop\Project\PhytoSim-AI`  
**Integration Architecture:** Self-contained FastAPI + SQLite + Next.js static export (`out/`) + PyTorch CUDA (`PaperCVDDMPredictor` singleton)  

---

## 1. End-to-End Pipeline Flow Verified

1. **Image & Environmental Ingestion (`POST /api/pipeline/diagnose`):**
   - Accepts `multipart/form-data` (`file` PNG/JPEG/WEBP <= 10MB or `scan_id`, optional `field_id`, `crop_box`, `days` 1–365, `env` JSON or individual fields) or `application/json`.
   - Rejects corrupt/empty images (`422`), out-of-range/NaN/bool environmental inputs (`422`), and unknown `scan_id` (`404`).
2. **CVDDM & Severity (`PaperCVDDMPredictor` singleton):**
   - Loaded once under `threading.Lock()` from `models/cvddm/best.pt` on RTX 4050 CUDA.
   - Verified across all 13 crops (`apple`, `chilli`, `corn`, `cotton`, `grape`, `groundnut`, `orange`, `peach`, `potato`, `rice`, `soybean`, `strawberry`, `tomato`) using `research/samples/`.
3. **MCCE Cause Analysis (`BayesianMCCE` / `explain_causes`):**
   - Produces 7 causal posteriors (`sum == 1.0`), `uncertainty_entropy`, `environmental_risk`, and explicit `missing_features` without fabricating missing measurements.
4. **Treatment & Prevention (`recommend_management`):**
   - Deterministically retrieves verified citations & URLs from `knowledge_documents` / `resources/references.json`, handles `healthy` plants with empty `treatment_options`, and enforces `dosages_generated: false`.
5. **DPSM Progression Simulation (`ContextMarkovDPSM` / `run_dpsm_projection`):**
   - Projects 5 scenarios over `days`, preserving `[0, 1]` severity bounds and probability simplex invariants, and includes `persistence_baseline` + `limitations_disclaimer`.
6. **Persistence, History & Reports:**
   - Saves `scans`, `uploaded_images`, `risk_assessments`, and `audit_logs`; verified via `GET /api/history` and PDF report download in Playwright (`field.spec.ts`).

---

## 2. Self-Containment & Portability Audit

- **External Reference Scan:** Scanned `backend/*.py`, `src/phytosim_v4/*.py`, `src/phytosim_v2/*.py`, `START_PHYTOSIM.bat`, `RUN_TESTS.bat`, `SETUP.bat`, `START_PHYTOSIM_REVIEW.bat` for `../src`, `../runs`, `DINO`, `PhytoSim-Fieldwork`, and hardcoded user paths -> **0 external dependencies found**.
- **Checksums:** `models/ARTIFACT_MANIFEST.json` and `SHA256SUMS.txt` track `20` artifacts including `models/cvddm/best.pt` (`08f88cc1219959bf2465fc4d41e8e420b46dd0ee3c74423bf32d02db6dbc3ea4`).
- **Dual-Environment Compatibility:**
  - CPU-only `.venv`: `45 passed, 4 skipped in 10.89s` (4 GPU-only tests in `test_e2e_pipeline.py` skipped cleanly; `inference="disabled"`).
  - Self-contained GPU `.venv_gpu` (`RUN_TESTS.bat`): `48 passed, 1 skipped in 16.85s` (`inference="enabled"`, `cuda=True`).

---

## 3. Frontend & Server Restart Reliability

- **Next.js Production Build (`npm run build`):** Passed (`35/35` static pages generated in `575ms`).
- **Playwright Browser E2E (`application.spec.ts`, `field.spec.ts`, `pipeline.spec.ts`):**
  - Against CPU `.venv`: `4 passed (13.7s)` (graceful `503` handling on `/api/pipeline/diagnose`).
  - Against GPU `.venv_gpu`: `4 passed (13.7s)` with `POST /api/pipeline/diagnose -> 200 OK`, 0 `pageerror`s, 0 Axe WCAG 2.1 AA violations.
- **Restart Reliability (`START_PHYTOSIM_REVIEW.bat` / `STOP_PHYTOSIM.bat`):**
  - Cycle 1: `GET /api/health` -> `inference=enabled`, `llm=disabled`.
  - Clean stop -> Cycle 2 restart: `GET /api/health` -> `inference=enabled`, `llm=disabled`.
