# PhytoSim-AI — Changed & Created Files Manifest

## Modified Files
- `.gitignore` — Excluded `.venv*`, `models/**/*.pt`, `models/**/*.pth`, `research/samples/`, `research/datasets/`, credentials, and runtime state.
- `START_PHYTOSIM.bat` — Auto-selects `.venv_gpu` (fallback `.venv`) and checks `models/cvddm/best.pt`.
- `backend/contracts.py` — Updated/aligned 4-wire contracts (`CVDDM`, `MCCE`, `AKM`, `DPSM`).
- `backend/gateway.py` — Self-contained `APP_ROOT` paths, `PaperCVDDMPredictor` lazy singleton, `MCCEAdapter`, `DPSMAdapter`, `engine_status()`, and strictly disabled `AKM`.
- `backend/main.py` — Real per-module `GET /api/health`, `GET /api/catalog` (`108` vision / `114` catalog coverage), `GET /api/history`, and unified `POST /api/pipeline/diagnose`.
- `backend/services.py` — Added `build_env_vector()` validation/masking and fixed SQLAlchemy 2.0 FTS5 `.bindparams(terms=...)` in `search()`.
- `app/client.tsx` — Wired `DiagnosisPipeline` into `/diagnosis/` and `/severity/`, added dashboard quick card and `/scans/` `Diagnose →` link.
- `app/workflows.tsx` — Added `Diagnose →` links on Scanner, `LLM / Generative AI: Disabled` banner in Assistant, and live `/api/health` in Models.
- `app/views.ts` & `app/style.css` — Added pipeline/env field labels and light/dark theme styling.
- `models/cvddm/manifest.json` — Updated `expected_weight_location` to `models/cvddm/best.pt` and `integration_status` to `ready_local_checkpoint`.
- `tests/test_fieldwork.py` — Preserved CPU-only boundary checks (`PHYTOSIM_REQUIRE_CPU_ONLY=1` / `.venv`) while supporting `.venv_gpu`.

## Created Files & Directories
- `backend/treatment.py` — Deterministic non-LLM `recommend_management()` with `646` indexed references and zero dosage fabrication.
- `app/pipeline.tsx` — `DiagnosisPipeline` React component for the full non-LLM E2E workflow.
- `e2e/pipeline.spec.ts` — Playwright + Axe WCAG 2.1 AA test for `/diagnosis/`.
- `tests/test_env_engine.py`, `tests/test_treatment_engine.py`, `tests/test_e2e_pipeline.py` — Independent unit & 13-crop E2E test suites.
- `src/phytosim_v4/{__init__.py, cvddm_infer.py}` & `src/phytosim_v2/{__init__.py, cvddm.py, augmentations.py, losses.py, mcce.py, dpsm.py}` — Consolidated inference & modeling modules.
- `models/cvddm/{best.pt, classes.json, config.json, eval-test-two-track.json, probe_paper_v2.json}` & `models/ARTIFACT_MANIFEST.json`, `SHA256SUMS.txt`.
- `research/{benchmarks, datasets, evaluation, manifests, samples}` — Consolidated evaluation artifacts and 26 real test images (healthy + diseased across 13 crops).
- `requirements-gpu.txt`, `SETUP.bat`, `RUN_TESTS.bat`, `START_PHYTOSIM_REVIEW.bat`.
- `review_readiness/` — QA deliverables (`FINAL_MODULE_STATUS.md`, `INTEGRATION_REPORT.md`, `RESEARCH_VALIDATION_REPORT.md`, `KNOWN_LIMITATIONS.md`, `CHANGED_FILES.md`, `DEMONSTRATION_GUIDE.md`, `TEST_RESULTS.json`, `TEST_RESULTS.csv`, `logs/`, `screenshots/`).
