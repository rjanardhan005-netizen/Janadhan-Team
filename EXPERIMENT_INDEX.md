# PhytoSim AI — Experiment Index

## 1. Completed Vision & Multimodal Experiments
- **PaperCVDDM (`models/cvddm/`):** EfficientNet-B3 + 6-layer Transformer fusion trained on `94,072` processed records (`108` classes / `13` crops). Archived eval: `94.5209%` (`12,940` held-out images); reproduced: `94.4977%`.
- **8 Comparative Baselines (`baselines/`):** `alexnet`, `densenet_121`, `efficientnet_b3`, `mobilenetv3`, `resnet_50`, `swin_tiny`, `vgg16`, `vit_b_16` (`baseline_comparison.json`).
- **Experimental Severity Head:** Improved diseased-only severity from `68.27%` to `70.28%` (statistically inconclusive; preserved separately, not promoted over disclosed stage-0 reliability flags).
- **MCCE & DPSM (`src/phytosim_v2/`):** `BayesianMCCE` probable cause attribution; `ContextMarkovDPSM` evaluated against Corteva persistence baseline (`15` held-out site-seasons), leading to `persistence_fallback` recommendation.

## 2. Archived Unsuccessful Language Model Experiments (`archives/akm/`)
- **Custom ~50M AKM (`akm-freeze01`, `akm-paper-v2`, `akm-paper-v2-stable01`):** Pretraining + SFT runs; failed to achieve reliable multi-turn agricultural reasoning (`decoding_and_factuality_report.json`, `forensic_report.json`).
- **Fine-tuned Qwen3-0.6B (`akm-v3-*`, `akm-v4/`):** Continued pretraining + LoRA SFT (`pilot_lora`, `full_lora`), leakage audits (`dataset_leakage_audit.json`, `semantic_leakage_audit.json`). Archived transparently; replaced in production by external `Qwen3.5-2B` (Apache 2.0) grounded on `ag_kg.sqlite`.
