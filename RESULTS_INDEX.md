# PhytoSim AI — Results Index

All metrics distinguish **Archived**, **Reproduced**, **Experimental**, and **Current Verified** status:

1. **Vision Classification (`PaperCVDDM`, 108 classes / 13 crops):**
   - Archived (`models/cvddm/eval-test-two-track.json`, `n=12,940`): `94.5209%` accuracy, `85.8031%` macro-F1; Track-1 (39 classes, `n=8,617`): `95.5785%` accuracy, `95.4459%` macro-F1.
   - Reproduced (`n=12,940`): `94.4977%` accuracy.
   - Current Verified (`research/samples/`, `n=26` across all 13 crops): `26/26` (100%) crop & disease/healthy accuracy on RTX 4050 (`mean 57.6 ms` warm latency, `146.77 MB` peak VRAM).
2. **Severity Estimation (5-Stage CORAL `0..4`):**
   - Archived (`n=3,362` annotated subset): `97.3528%` exact, `0.9238` QWK.
   - Experimental Diseased-Only Audit: `68.27% -> 70.28%` (statistically inconclusive; stage-0 predictions on diseased leaves are explicitly flagged `severity_reliable=false`).
3. **DPSM Disease Progression (`research/manifests/dpsm_validation_audit.json`):**
   - Corteva potato late blight (`15` site-seasons): Markov `RMSE 0.0623 / 0.0535` vs Persistence baseline `RMSE 0.0459 / 0.0200`. Application surfaces `persistence_fallback` as `recommended_mode`.
4. **Agricultural Knowledge & Hybrid KG (`knowledge/ag_kg.sqlite`):**
   - `6,425` indexed documents, `853` entities, `2,170` typed relations across all 13 crops and 108 classes.
5. **End-to-End Application & Regression (`PhytoSim-AI`):**
   - CPU-only `.venv` (`PHYTOSIM_DISABLE_LLM=1`): `50 passed, 5 skipped in 12.27s`.
   - Frontend build: `35/35` static pages (`npm run build`).
   - Browser E2E (Playwright Chromium): `4/4 passed`.
