# PhytoSim AI — Preserved Research Evaluation Artifacts

This directory preserves **verified archived evaluation metrics** with exact SHA-256 provenance matching the original research outputs.

## 1. Archived CVDDM Evaluation (`research/benchmarks/cvddm_eval_test.json`)

- **Original Source:** `runs/received/DINO/PhytoSim-PaperCVDDM-01/vision-run/eval-test.json`
- **SHA-256:** `0315954faec6801db43bb34ec4d1e09473294420984165a522a1245169430cae`
- **Status:** Archived held-out evaluation (weights not bundled in this release)
- **Metrics:**
  - Track 2 (108 classes, `n = 12,940`): **94.5209%** accuracy, **85.8031%** macro-F1
  - Track 1 (39 classes, `n = 8,617`): **95.5785%** accuracy, **95.4459%** macro-F1
  - 5-stage Severity (`n = 3,362`): **97.3528%** exact-stage accuracy, **99.6431%** within-1-stage accuracy, QWK **0.923831**, MAE `0.035302`

## 2. Archived DPSM Held-Site-Season Study (`research/evaluation/dpsm_v2_held_site_season.json`)

- **Original Source:** `runs/study-evaluation/dpsm_v2_held_site_season.json`
- **SHA-256:** `a1cbc36e0b1e3b3ae193e86c61596208f11a18bebdb4c976d8d04a279ba82b88`
- **Status:** Archived held-site-season progression benchmark
- **Honest Baseline Comparison:**
  - **No intervention (`15` site-seasons, `11,582` transitions):** Persistence next-visit RMSE `0.0459` outperforms Markov prior (`0.0591`) and fitted CV Markov (`0.0623`); Markov exact-stage accuracy `0.9725` / `0.9723`, within-1-stage `0.9951`.
  - **Fungicide application (`18` site-seasons, `114,850` transitions):** Persistence next-visit RMSE `0.0200` outperforms Markov prior (`0.0541`) and fitted CV Markov (`0.0535`); Markov exact-stage accuracy `0.9904` / `0.9921`, within-1-stage `0.9993`.

## 3. Knowledge Catalog Provenance (`resources/references.json`)

- **646** indexed bibliographic references across **13 supported crops** (`apple`, `chilli`, `corn`, `cotton`, `grape`, `groundnut`, `orange`, `peach`, `potato`, `rice`, `soybean`, `strawberry`, `tomato`) and **114** distinct crop–catalog-label pairs.
- Contains **bibliographic citations and metadata only**—full copyrighted publications remain at their attributed URLs and are never redistributed.
