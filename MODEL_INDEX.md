# PhytoSim AI — Model Index

## 1. Production Vision & Multimodal Models (Inside `PhytoSim-AI/models/`)
| Model | Role | Location | Verification / Hash |
|---|---|---|---|
| **PaperCVDDM (`best.pt`)** | 108-class disease + 5-stage CORAL severity | `models/cvddm/best.pt` (`382.44 MB`) | SHA256 `08f88cc1219959bf2465fc4d41e8e420b46dd0ee3c74423bf32d02db6dbc3ea4`; `94.5209%` archived / `94.4977%` reproduced |
| **BayesianMCCE** | Probable cause posterior attribution | `src/phytosim_v2/mcce.py` | 7 causal classes, `observed_mask` missingness handling |
| **ContextMarkovDPSM** | Disease progression + persistence fallback | `src/phytosim_v2/dpsm.py` | 5-state Markov + `persistence_fallback` (`recommended_mode`) |
| **Qwen3.5-2B (Q4_K_M GGUF)** | External post-trained SLM (Apache 2.0) | `models/akm/Qwen3.5-2B-Q4_K_M.gguf` | External Alibaba Cloud model; grounded via `ag_kg.sqlite` |

## 2. Eight Comparative Vision Baselines (`baselines/`)
Comparison metrics, configs, and probes are consolidated in `PhytoSim-AI/baselines/` (`baseline_comparison.json`). Full `.pt` weights (`4,026.9 MB` total) are preserved in-place and SHA256-indexed in `PhytoSim-AI/baselines/baseline_weights_index.json`:
- `alexnet/best.pt` (`657.4 MB`)
- `densenet_121/best.pt` (`81.6 MB`)
- `efficientnet_b3/best.pt` (`125.0 MB`)
- `mobilenetv3/best.pt` (`50.0 MB`)
- `resnet_50/best.pt` (`272.0 MB`)
- `swin_tiny/best.pt` (`316.3 MB`)
- `vgg16/best.pt` (`1541.6 MB`)
- `vit_b_16/best.pt` (`983.0 MB`)

## 3. Archived Experimental Language Models (`archives/akm/`)
- **Custom ~50M AKM (`akm-freeze01`, `akm-paper-v2*`):** Archived logs, eval reports, and decoding audits in `archives/akm/`.
- **Fine-tuned Qwen3-0.6B (`akm-v3-*`, `akm-v4/`):** Archived leakage audits and eval reports in `archives/akm/`; full LoRA weights (`3,175.8 MB`) preserved in parent `runs/akm-v4/`. Did not meet reasoning/factuality bar for production deployment.
