# Model Integration Roadmap — PhytoSim AI

This document tracks the staged integration of trained AI models into the PhytoSim AI platform via `backend/gateway.py` and `models/*/manifest.json`.

## Phase 1: Vision Screening (`CVDDM` & Baselines) — *Awaiting Weight Packaging*
- **Target:** `PhytoSim-PaperCVDDM-01` (EfficientNet-B3 + Transformer, 108-class Track 2 + 39-class Track 1 + 5-stage CORAL severity) and 8 comparative baselines (`AlexNet`, `VGG16`, `ResNet-50`, `DenseNet-121`, `ViT-B/16`, `Swin-T`, `EfficientNet-B3`, `MobileNetV3`).
- **Contract:** `CVDDMRequest(image_id)` -> `CVDDMResult(disease, severity)` with SHA-256 verification and abstention thresholds.
- **Distribution:** GitHub Releases asset (`best.pt` / `best.onnx`) with published `.sha256`.

## Phase 2: Multimodal Causal Analysis (`MCCE`) — *Pending Paired Field Telemetry*
- **Target:** `PhytoSim-BayesianMCCE` fusing visual logits/latents with 8 soil & weather inputs (`temperature_c`, `humidity_pct`, `rainfall_mm_24h`, `soil_moisture_vwc_pct`, `ph`, `n_mg_kg`, `p_mg_kg`, `k_mg_kg`) via `observed_mask`.
- **Blocker:** Public leaf photography datasets lack paired lab NPK + microclimate telemetry; requires prospective field calibration.

## Phase 3: Agricultural Knowledge Model (`AKM`) — *Awaiting Release Clearance*
- **Target:** `PhytoSim-AKM` (LoRA fine-tuned local model + Hybrid RAG + GGUF Q8_0 / OpenAI-compatible local provider).
- **Distribution:** Dedicated Hugging Face / external model repo or Git LFS after upstream base-model and corpus license review.

## Phase 4: Disease Progression Simulation (`DPSM`) — *Pending Prospective Calibration*
- **Target:** `PhytoSim-ContextMarkovDPSM` calibrated on multi-site weather-linked trials.
- **Honesty Requirement:** Short-interval persistence (`0.0459` / `0.0200` RMSE) currently outperforms fitted Markov (`0.0623` / `0.0535` RMSE) on next-visit prediction; future models must demonstrate statistically validated improvement before claiming superiority.
