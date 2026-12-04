# PhytoSim AI — Model Integration Guide

## 1. Self-Contained Model Layout (`PhytoSim-AI/models/`)
- `models/cvddm/best.pt` — Trained `PaperCVDDM` vision + 5-stage CORAL severity checkpoint (`382.44 MB`).
- `models/akm/Qwen3.5-2B-Q4_K_M.gguf` — External Apache 2.0 `Qwen/Qwen3.5-2B` quantized GGUF loaded via embedded `llama-cpp-python`.

## 2. Adaptive Low-Memory Runtime (`PHYTOSIM_MEMORY_PROFILE`)
- `4gb`: `n_ctx=1024`, `n_gpu_layers=0`, `max_tokens=256`, `rag_limit=3`, sequential model unloading + deterministic KG fallback.
- `6gb`: `n_ctx=1536`, `n_gpu_layers=12`, `max_tokens=384`, `rag_limit=4`.
- `8_12gb`: `n_ctx=2048`, `n_gpu_layers=20`, `max_tokens=512`, `rag_limit=5`, hybrid retrieval.
- `16gb_plus`: `n_ctx=4096`, `n_gpu_layers=-1` (full RTX 4050 offload), `max_tokens=640`, `rag_limit=6`.

## 3. Non-LLM Mode Toggle
Set `PHYTOSIM_DISABLE_LLM=1` (or run inside CPU-only `.venv`) to disable `AKM` while keeping CVDDM/MCCE/DPSM/Treatment/KG search operational.
