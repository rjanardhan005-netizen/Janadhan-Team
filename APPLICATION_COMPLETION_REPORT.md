# PhytoSim AI — Application Completion Report

- **Frontend:** Next.js static export (`35/35` pages) including `/diagnosis/`, `/severity/`, `/assistant/`, `/models/`, `/crops/`, `/diseases/`, `/history/`, `/reports/`.
- **Backend:** FastAPI + SQLite (`fieldwork.sqlite` + `ag_kg.sqlite`) with full authentication, RBAC/ownership checks, farm/field CRUD, scan upload, unified `/api/pipeline/diagnose`, `/api/gateway`, `/api/chat/{id}`, `/api/chat/{id}/stream`, and CSV/JSON/PDF exports.
- **Self-Contained Runtime:** Works in CPU-only `.venv` (`PHYTOSIM_DISABLE_LLM=1`, `50 passed, 5 skipped`) and GPU `.venv_gpu` (`PaperCVDDM` + `Qwen3.5-2B-Q4_K_M.gguf` + `ag_kg.sqlite`).
