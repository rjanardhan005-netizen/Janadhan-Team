# PhytoSim AI — Application Feature Tracker

| Feature | Status | Location |
|---|---|---|
| End-to-End Image Diagnosis (`POST /api/pipeline/diagnose`) | Complete | `backend/main.py`, `app/pipeline.tsx` |
| 108-Class CVDDM + 5-Stage CORAL Severity + Reliability Flag | Complete | `src/phytosim_v4/cvddm_infer.py` |
| MCCE Probable Cause Attribution | Complete | `src/phytosim_v2/mcce.py` |
| DPSM Simulation + Persistence Fallback | Complete | `src/phytosim_v2/dpsm.py` |
| Deterministic Treatment & Citations (646 refs / 114 pairs) | Complete | `backend/treatment.py` |
| SQLite Agricultural Knowledge Graph + FTS5 (`ag_kg.sqlite`) | Complete | `backend/ag_kg.py` |
| Local SLM (`Qwen3.5-2B-Q4_K_M.gguf`) + Adaptive 4/6/8-12/16+ GB Profiles | Complete | `backend/akm_engine.py` |
| Streaming Agricultural Assistant + Citations + Fallback | Complete | `backend/main.py`, `app/workflows.tsx` |
| Farm/Field/History/CSV-JSON-PDF Exports | Complete | `backend/main.py`, `app/client.tsx` |
| Windows One-Click Scripts (`SETUP.bat`, `RUN_TESTS.bat`, `START_PHYTOSIM.bat`) | Complete | `PhytoSim-AI/*.bat` |
