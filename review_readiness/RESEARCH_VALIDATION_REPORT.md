# PhytoSim-AI — Research Validation Report

**Audit Scope:** Independent verification of PhytoSim-AI non-LLM scientific modules against held-out datasets, field trial benchmarks, and published paper specifications (`Plant_Disease_Paper.docx` / `PUBLISHED_PAPER_COMPLIANCE.md`).  
**Operational Mode:** Strictly non-LLM (`llm_used=false`, `akm_available=false`).

---

## 1. CVDDM & Severity Engine (`PaperCVDDMPredictor`)

- **Checkpoint:** [best.pt](file:///c:/Users/Janardhan/Desktop/Project/runs/received/DINO/PhytoSim-PaperCVDDM-01/runs/DINO/vision/best.pt) (epoch 6, `best_loss = 0.049858`)
- **Held-Out Evaluation Artifact:** [eval-test.json](file:///c:/Users/Janardhan/Desktop/Project/runs/received/DINO/PhytoSim-PaperCVDDM-01/vision-run/eval-test.json)
  - **Track 2 (108-class `(crop, disease)` across 13 crops):** `count = 12,940`, `accuracy = 0.945209` (94.52%), `macro_precision = 0.8501`, `macro_recall = 0.8881`, `macro_f1 = 0.8580`.
  - **Track 1 (39-class PlantVillage subset):** `count = 8,617`, `accuracy = 0.955785` (95.58%), `macro_precision = 0.9682`, `macro_recall = 0.9428`, `macro_f1 = 0.9545`.
  - **5-Stage Ordinal Severity (0–4, CORAL):** `count = 3,362`, `mae = 0.0353`, `osl_exact = 0.9735` (97.35%), `osl_within_1 = 0.9964` (99.64%), `qwk = 0.9238`.
- **Independent Verification:**
  - `tests_v2/test_cvddm_real.py`: `6 passed` on RTX 4050 CUDA (`mean_ms = 15.20`, `p95_ms = 17.20`, `peak_alloc_mb = 146.77`, `peak_reserved_mb = 168.00`).
  - `PhytoSim-AI/tests/test_e2e_pipeline.py`: Verified end-to-end `/api/pipeline/diagnose` predictions across all **13 supported crops** (`apple`, `chilli`, `corn`, `cotton`, `grape`, `groundnut`, `orange`, `peach`, `potato`, `rice`, `soybean`, `strawberry`, `tomato`), healthy vs. diseased classification, and severity levels `0–4`.

---

## 2. MCCE Bayesian Cause Analysis (`BayesianMCCE` / `explain_causes`)

- **Architecture:** 7 causal categories, 10 environmental/contextual features (`temperature_c`, `humidity_pct`, `rainfall_mm_24h`, `soil_moisture_vwc_pct`, `ph`, `n_mg_kg`, `p_mg_kg`, `k_mg_kg`, `region`, `season`) with explicit `observed_mask`.
- **Missing Data & Integrity:** Unobserved features are masked out without fabricating defaults (`provenance.fabricated = False`). Outputs include `causal_posteriors` (valid 7-element probability simplex summing to 1.0), `uncertainty_entropy`, `environmental_risk`, `missing_features`, and an explicit disclaimer distinguishing probable causal hypotheses from confirmed diagnoses.
- **Independent Verification:**
  - `tests_v2/test_mcce_real.py`: `5 passed` (plus `test_bayesian_mcce_7_causes_and_10_features` in `test_paper_v2_suite.py`, `6 passed` total).
  - Verified inside `/api/pipeline/diagnose` for full, partial, and completely missing environmental vectors.

---

## 3. DPSM Disease Progression Simulation (`ContextMarkovDPSM` / `run_dpsm_projection`)

- **Architecture:** 5-state discrete-time tridiagonal Markov chain (`healthy`, `mild`, `moderate`, `severe`, `critical`) with adjacent-only transitions, weather-modulated transition rates, and 5 intervention scenarios (`no_intervention`, `fungicide_application`, `nutrient_supplementation`, `irrigation_optimization`, `integrated_disease_management`).
- **Held-Out Field Trial Benchmark:** [dpsm_v2_held_site_season.json](file:///c:/Users/Janardhan/Desktop/Project/runs/study-evaluation/dpsm_v2_held_site_season.json) (`corteva-potato-late-blight.txt`, `zenodo_6352735`):
  - **`no_intervention` (15 held-out site-seasons, 11,582 transitions):**
    - `persistence_next_visit_rmse = 0.0459`
    - `markov_prior_next_visit_rmse = 0.0591`
    - `markov_fitted_cv_next_visit_rmse = 0.0623`
    - `empirical_mean_endpoint_rmse = 0.2688`
    - `markov_fitted_cv_exact_stage_acc = 0.9723`, `within_1_stage_acc = 0.9951`
  - **`fungicide_application` (18 held-out site-seasons, 114,850 transitions):**
    - `persistence_next_visit_rmse = 0.0200`
    - `markov_prior_next_visit_rmse = 0.0541`
    - `markov_fitted_cv_next_visit_rmse = 0.0535`
    - `empirical_mean_endpoint_rmse = 0.3527`
    - `markov_fitted_cv_exact_stage_acc = 0.9921`, `within_1_stage_acc = 0.9993`
- **Critical Scientific Caveat:** Next-visit persistence (`0.0459` / `0.0200` RMSE) outperforms the Markov model (`0.0623` / `0.0535` RMSE) on short-interval next-visit prediction. Both `run_dpsm_projection` and `/api/pipeline/diagnose` expose `persistence_baseline` and `limitations_disclaimer` transparently.
- **Independent Verification:** `tests_v2/test_dpsm_real.py`: `5 passed` (including 365-day stability, simplex invariants, and bounds).

---

## 4. Environmental & Treatment Engines (`build_env_vector` / `recommend_management`)

- **Environmental Validation:** `build_env_vector` enforces strict physical bounds (`temperature_c` `[-100, 80]`, `humidity_pct` `[0, 100]`, `rainfall_mm_24h` `[0, 5000]`, `soil_moisture_vwc_pct` `[0, 100]`, `ph` `[0, 14]`, `N/P/K` `[0, 1e9]`), rejects NaN/Inf/bool/conflicts with HTTP 422, and never fabricates missing fields or offline weather.
- **Treatment Retrieval:** `recommend_management` deterministically queries seeded `knowledge_documents` or [references.json](file:///c:/Users/Janardhan/Desktop/Project/PhytoSim-AI/resources/references.json) (`646` indexed references across `13` crops and `114` crop-disease pairs), preserves exact source URLs, returns no curative chemical options for `healthy` plants, and enforces `dosages_generated = False`, `efficacy_fabricated = False`, `llm_used = False`.
- **Independent Verification:** `tests/test_env_engine.py` (`25 passed`) and `tests/test_treatment_engine.py` (`7 passed`).
