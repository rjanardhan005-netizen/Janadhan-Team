# PhytoSim-AI — Local Verification Report

**Application Root:** `C:\Users\Janardhan\Desktop\Project\PhytoSim-AI`  
**Mode:** Strictly Non-LLM (`llm_used: false`, `akm.available: false`)  
**GPU Runtime:** `.venv_gpu` (`torch 2.5.1+cu121`, `cuda=True`, NVIDIA GeForce RTX 4050 Laptop GPU)  
**CPU Runtime:** `.venv` (CPU-only boundary preserved)

---

## Verification Summary (0 Failures)

1. **`RUN_TESTS.bat` (`.venv_gpu`, RTX 4050):** `48 passed, 1 skipped in 17.85s` (`review_readiness/logs/run_tests_bat.log`).
2. **CPU-Only Regression (`PHYTOSIM_REQUIRE_CPU_ONLY=1`, `.venv`):** `45 passed, 4 skipped in 10.78s` (`review_readiness/logs/cpu_only_pytest.log`).
3. **26-Image 13-Crop RTX 4050 Verification (`research/samples/`):** `26/26 PASSED` (`13` diseased + `13` healthy across all 13 crops; `severity_stage` matches `severity_level/4`; `10` stage-0 diseased samples flagged `severity_reliable=False` with `severity_note`; `recommended_mode="persistence_fallback"`, `fallback_used=True`, `llm_used=False`, `akm.available=False`; `review_readiness/logs/26_image_rtx4050_check.log`).
4. **Next.js Production Build (`npm run build`):** Passed (`35/35` static pages generated in `813ms`, `review_readiness/logs/frontend_build.log`).
5. **Default Playwright Browser E2E (`npx playwright test`):** `4 passed (20.4s)` (`application.spec.ts`, `field.spec.ts`, `pipeline.spec.ts` using `.venv_gpu` + `chromium`, `POST /api/pipeline/diagnose -> 200 OK`, `0` Axe WCAG 2.1 AA violations, `review_readiness/logs/playwright_default_e2e.log`).
6. **Self-Containment & Restart Reliability:** `0` external path references (`../src`, `../runs`, `DINO`, user-home) in `backend/`, `src/`, or `.bat` scripts; `START_PHYTOSIM_REVIEW.bat` / `STOP_PHYTOSIM.bat` 2-cycle restart verified (`inference=enabled`, `llm=disabled`).
