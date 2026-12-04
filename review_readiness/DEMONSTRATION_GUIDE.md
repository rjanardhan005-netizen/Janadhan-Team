# PhytoSim-AI — Reviewer Demonstration Guide

## 1. Quick Start (RTX 4050 GPU Mode)
1. Double-click or run from `C:\Users\Janardhan\Desktop\Project\PhytoSim-AI`:
   ```bat
   START_PHYTOSIM_REVIEW.bat
   ```
   This automatically selects `.venv_gpu\Scripts\python.exe` (falling back to `.venv\Scripts\python.exe` if GPU venv is absent), starts the FastAPI server on `http://127.0.0.1:8974`, and opens `/dashboard/` in your browser.
2. To stop the server cleanly:
   ```bat
   STOP_PHYTOSIM.bat
   ```

## 2. Live E2E Walkthrough
1. **Register / Sign In:** Create a researcher account on `/register/`.
2. **Verify Module Health (`/models/`):**
   - Confirm `CVDDM`, `MCCE`, `DPSM`, `Treatment`, and `Environment` show **Available**.
   - Confirm `AKM / LLM` explicitly shows **Disabled (unavailable)**.
3. **Run Non-LLM Diagnosis (`/diagnosis/`):**
   - Upload any sample image from `research/samples/<crop>/` (e.g. `research/samples/tomato/diseased_bacterial_spot.jpg` or `research/samples/apple/healthy_healthy.jpg`).
   - Optionally enter environmental measurements (e.g., `temperature_c: 24.5`, `humidity_pct: 88.0`) or leave blank to observe unfabricated `missing_fields` handling.
   - Click **Run Non-LLM Diagnosis**.
   - Inspect:
     - **CVDDM & Severity:** Crop, disease, confidence, top-2 margin, 5-stage severity (`0/4`–`4/4`), and stage probabilities.
     - **MCCE Probable Causes:** 7 causal posteriors labeled as probable contributing factors + masked missing features.
     - **Treatment & Prevention:** Verified citations with source URLs, healthy-plant empty `treatment_options`, and zero-dosage-fabrication notice.
     - **DPSM Simulation:** 5-scenario severity projection chart with 95% uncertainty band and Corteva persistence-baseline caveat.
4. **Diagnosis History (`/diagnosis/` & `/reports/`):**
   - View persisted `risk_assessments` records and export CSV/JSON/PDF reports.

## 3. Running Automated Tests
```bat
RUN_TESTS.bat
```
- Runs the full backend & E2E test suite under `.venv_gpu` (`48 passed, 1 skipped`).
- For CPU-only boundary verification: `.\.venv\Scripts\python.exe -m pytest tests -v` (`45 passed, 4 skipped`).
