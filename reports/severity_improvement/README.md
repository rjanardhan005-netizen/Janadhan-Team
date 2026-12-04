# PhytoSim-AI severity improvement | 4 December 2026

The selected severity head improved five net predictions on the historical graded test split. This is an experimental result. The paired exact two-sided p-value was 0.332 (11 fixes and 6 losses). All net gains came from rice sheath blight. No independent external test cohort was available. The archived test split was excluded from head fitting and selection but had already been used in prior project evaluations.

| Measure | Original | Experimental routing |
|---|---:|---:|
| Graded validation accuracy | 179/244 | 184/244 |
| Graded test accuracy | 170/249 (68.27%) | 175/249 (70.28%) |
| Macro-F1, stages with support | 0.6585 | 0.6978 |
| Expected-stage MAE | 0.4027 | 0.3793 |
| Quadratic weighted kappa | 0.7457 | 0.7670 |
| Stage 1 recall | 78.23% | 79.03% |
| Stage 2 recall | 64.06% | 56.25% |
| Stage 3 recall | 56.41% | 74.36% |
| Stage 4 recall | 45.45% | 54.55% |
| Graded disease called zero | 21 | 21 |
| Rice exact | 160/217 | 165/217 |
| Cotton exact | 10/32 | 10/32 |
| Historical severity subset including healthy | 97.3528% | 97.5015% |
| BF16 disease classification | 12228/12940 | 12228/12940 |

The archived disease score was 12231/12940. The replay discrepancy of three net correct predictions remains unresolved. Independent FP32 inference changed 15 disease decisions versus BF16 and scored 94.4822% with either head. No disease logit changed within either paired comparison. The original best.pt hash is unchanged. Original and independent CORAL decoding agreed on every test stage.

## What the app does

On restart the predictor automatically uses the verified experimental head for raw estimates only when disease confidence reaches 0.80 for rice sheath blight or cotton bacterial blight, fusarium wilt or leaf curl virus. The remaining predictions retain the original head. Missing or incompatible weights fall back to the original. Set PHYTOSIM_SEVERITY_HEAD=original before startup to disable the experimental head. The runtime needs no sibling data or network access. Reproducing the source audit and feature extraction uses existing read-only sibling datasets.

Only confident healthy classifications with matching zero grades can initialize automatic forecasts. All diseased grades remain unverified. MCCE uses disease and environmental evidence without severity. Treatment receives no unverified grade. New scan and assessment records, exports and the interface carry the warning or withheld status. Historical records were not rewritten. Separate manual forecasts require an explicit starting value or normalized distribution. Ordinal expected stage divided by four is a model score, never measured lesion area.

The 26 audit images are reused test cases. No image qualified for the new head. The graded cotton case scored 0.77 disease confidence. All 26 retained identical raw probabilities and top-three disease outputs. Ten of 13 diseased images still returned raw zero and all 13 were withheld from forecasting. Only one diseased audit specimen had a reference grade.

## Segmentation

CitrusUAT leaf foreground IoU was 0.97774 and Dice was 0.98873 over 29 test images against source-generated silhouettes. These are not lesion scores. No validated lesion masks were available. The offline measure function in src/phytosim_v4/lesion_area.py divides reviewed affected pixels by reviewed leaf pixels, rejects inconsistent masks, poor quality and nonlocalized symptoms, and accepts cited crop/disease scales. No thresholds are shipped. Automatic lesion grading remains unavailable.

## Evidence

- [Forensic audit](forensics.md) and [dataset inventory](dataset_audit.md)
- [Training and selection](training.md), [confusion matrices](training_test.json), [deployment parity](training_parity.json) and [precision sensitivity](training_precision.json)
- [Audit cases](audit26.csv), [before](before.json) and [after](after.json). Run scripts/replay_severity.py with an output filename using the original setting and then the default.
- [Leaf experiment](leaf_experiment.md)
- [PyTorch environment](regression.log) 52 passed, one CPU-only skip. [CPU suite](cpu-suite.log) 48 passed, five optional-dependency skips. Both emitted a TestClient deprecation warning. The initial sandbox run stalled and was stopped after the isolated rerun passed. [Production build](build.log) and [four browser tests](browser.log) passed.
