# PhytoSim-AI — Known Limitations & Scientific Caveats

1. **Non-LLM Operation (`AKM` / `LM Studio` Disabled):**
   - Conversational LLM (`AKM`) and external LLM endpoints are intentionally disabled (`llm_used: false`, `akm.available: false`, `status: "unavailable"`). All explanations, causal summaries, and treatment recommendations are deterministic and grounded in model outputs and verified extension references.

2. **DPSM Persistence Baseline & Uncalibrated Scenarios:**
   - On held-out Corteva potato late blight site-seasons ([dpsm_v2_held_site_season.json](file:///c:/Users/Janardhan/Desktop/Project/runs/study-evaluation/dpsm_v2_held_site_season.json)), a simple persistence baseline achieves lower next-visit RMSE (`0.0459` untreated, `0.0200` fungicide) than `ContextMarkovDPSM` (`0.0623` untreated, `0.0535` fungicide).
   - Empirical field validation covers Corteva potato late blight (`no_intervention` and `fungicide_application`). `nutrient_supplementation`, `irrigation_optimization`, and `integrated_disease_management` trajectories, as well as the remaining crops, use literature-guided priors rather than per-crop fitted longitudinal trials.

3. **MCCE Observational & Causal Scope:**
   - The `vision_v3` image dataset has `0` paired environmental sensor rows (`images_test.csv` environmental columns are empty), so `PaperCVDDMPredictor` sets `used_environment = False`.
   - `BayesianMCCE` fuses visual logits/latent features with user-supplied environmental measurements when present, and masks out missing features without fabrication. Its outputs represent **probable contributing factors**, not confirmed laboratory etiology.

4. **Treatment Dosage & Efficacy Policy:**
   - `recommend_management` never invents pesticide application rates, dosages, or quantitative efficacy percentages (`dosages_generated: false`, `efficacy_fabricated: false`). Users must consult local extension labels for product rates.

5. **Runtime Environment Split:**
   - `PhytoSim-AI/.venv` is intentionally CPU-only (`torch` absent), so `GET /api/health` reports `inference: "disabled"` when launched with that venv.
   - Real RTX 4050 CUDA inference requires launching with `C:\Users\Janardhan\Desktop\Project\.venv\Scripts\python.exe` (handled automatically by `START_PHYTOSIM_REVIEW.bat`).

6. **CVDDM Confidence & Abstention:**
   - Predictions with `confidence < 0.45` or `top2_margin < 0.08` are flagged `abstained = True` with an explicit `uncertainty_reason`. Out-of-distribution non-leaf photos are not guaranteed to be rejected by a dedicated OOD detector beyond confidence/margin abstention.
