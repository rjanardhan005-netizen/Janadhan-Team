# PhytoSim AI — Model Integration Roadmap (Completed & Future)

- **Phase 1 (Completed):** CPU-only model-independent application shell (`34` modules, SQLite + FTS5, security controls).
- **Phase 2 (Completed):** Self-contained `PaperCVDDM` (`models/cvddm/best.pt`), `BayesianMCCE`, `ContextMarkovDPSM` (with `persistence_fallback`), `build_env_vector`, and deterministic `treatment.py` integrated into `POST /api/pipeline/diagnose` and `/api/gateway`.
- **Phase 3 (Completed):** Disk-backed SQLite Agricultural Knowledge Graph (`knowledge/ag_kg.sqlite`: 6,425 docs, 853 entities, 2,170 relations) + Evidence Packet Builder + `Qwen3.5-2B-Q4_K_M.gguf` with adaptive 4/6/8-12/16+ GB memory profiles and `/api/chat/{id}/stream`.
- **Phase 4 (Future Research):** Expand dense 0–4 severity annotations across all 13 crops and calibrate DPSM progression parameters on multi-site longitudinal field trials.
