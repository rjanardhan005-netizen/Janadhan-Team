# PhytoSim AI — Model API Contracts (`schema_version: "1.0"`)

- **`GET /api/health`:** Reports real per-engine availability (`cvddm`, `mcce`, `dpsm`, `treatment`, `env`, `akm`), `inference: "enabled"|"disabled"`, `llm: "enabled"|"disabled"`, and `akm_available`.
- **`POST /api/pipeline/diagnose`:** Unified non-LLM vision + MCCE + treatment + DPSM pipeline (`multipart/form-data` or JSON `scan_id`). Always sets `llm_used=false`.
- **`POST /api/gateway`:** Component gateway (`CVDDM`, `MCCE`, `DPSM`, `AKM`). `AKM` returns `status="complete"` with `outputs.{text, citations, llm_used, profile, evidence_packet}` when enabled, or `status="unavailable"` when `PHYTOSIM_DISABLE_LLM=1` / CPU-only `.venv`.
- **`POST /api/chat/{id}` & `POST /api/chat/{id}/stream`:** Hybrid KG + Evidence Packet + local SLM (`Qwen3.5-2B-Q4_K_M.gguf`) with automatic deterministic KG fallback and SSE token streaming.
