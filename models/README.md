# PhytoSim AI — Model Integration Directory

This directory defines **versioned model manifests and integration boundaries** for future trained weights.
**No trained model weights are distributed in this GitHub release.** When weights are absent, `backend/gateway.py` activates `Disabled` adapters returning `available: false`, `status: "unavailable"`, and `outputs: null`—never synthetic or fabricated predictions.

## Directory Layout

- `manifest.example.json`: Canonical schema template for model manifests.
- `cvddm/manifest.json`: Dual-track leaf disease & 5-stage CORAL severity vision model (`PaperCVDDM`).
- `mcce/manifest.json`: Multimodal Causal Cause Estimator (`BayesianMCCE`) with missing-modality masking.
- `akm/manifest.json`: Agricultural Knowledge Model (`AKM`) + local hybrid RAG / GGUF-compatible provider contract.
- `dpsm/manifest.json`: Disease Progression Simulation Model (`ContextMarkovDPSM`) and persistence baseline specification.
- `baselines/manifest.json`: Standard vision baseline architectures (AlexNet, VGG16, ResNet-50, DenseNet-121, ViT-B/16, Swin-T, EfficientNet-B3, MobileNetV3).

## Planned Weight Distribution Policy

- **Small/Medium Adapters & Vision Checkpoints (< 2 GB):** GitHub Releases assets with published SHA-256 digests (`*.sha256`).
- **Large Foundation/Merged Checkpoints & GGUF Quantizations:** Dedicated external model repository (e.g., Hugging Face Hub) or Git LFS, subject to upstream base-model license verification.
