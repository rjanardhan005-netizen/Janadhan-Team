# PhytoSim AI — Troubleshooting Guide

1. **`CVDDM` or `AKM` shows `unavailable`:** Ensure you are launching via `START_PHYTOSIM.bat` (uses `.venv_gpu`), `models/cvddm/best.pt` and `models/akm/*.gguf` exist, and `PHYTOSIM_DISABLE_LLM` is not set to `1`.
2. **Low RAM / 4 GB Device:** Set `PHYTOSIM_MEMORY_PROFILE=4gb` to enable `n_ctx=1024`, CPU-safe batching, sequential unloading, or `PHYTOSIM_DISABLE_LLM=1` for instant deterministic Knowledge Graph answers.
3. **Playwright on Windows without Edge:** `playwright.config.ts` automatically falls back to Chromium; clear `HTTP_PROXY`/`HTTPS_PROXY` if localhost health checks are intercepted by a local proxy.
4. **Rebuilding Knowledge Graph:** Delete `knowledge/ag_kg.sqlite` or run `python -c "from backend.ag_kg import build_knowledge_graph; build_knowledge_graph(force=True)"`.
