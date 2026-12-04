# PhytoSim AI — Training Code Index

**Consolidated Location:** `PhytoSim-AI/training/` (`312` scripts in `training/scripts/`, `3` configs in `training/configs/`)  
**Runtime Inference & Core Models:** `PhytoSim-AI/src/` (`phytosim_v2/` & `phytosim_v4/`)

## Directory Breakdown
- `training/scripts/data/` — Dataset ingestion, split generation, manifest builders, severity discovery (`discover_severity_env_dpsm.py`, `ingest_rice_severity_v3.py`), and knowledge corpus builders.
- `training/scripts/train/` — Phase 1/2 vision & AKM training pipelines.
- `training/scripts/train_v2/` — `PaperCVDDM` focal + CORAL ordinal regression training, `BayesianMCCE`, `ContextMarkovDPSM`, and baseline training scripts.
- `training/scripts/v4/` — `v4` evaluation, LoRA SFT/CPT experiments, leakage audits, and export scripts.
- `training/configs/` — `paper_v2.json`, `prototype.json`, `akm_v3_identity.json`.
- `src/phytosim_v2/` & `src/phytosim_v4/` — Production `PaperCVDDM`, `CoralOrdinalLoss`, `BayesianMCCE`, `ContextMarkovDPSM`, and `PaperCVDDMPredictor`.
