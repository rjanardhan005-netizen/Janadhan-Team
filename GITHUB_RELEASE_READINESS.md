# PhytoSim AI — GitHub Release Readiness

- **Model-Independent CI Compatibility:** CPU-only `requirements.txt` + `PhytoSim-AI/.venv` passes `50 passed, 5 skipped` with `PHYTOSIM_DISABLE_LLM=1` and `PHYTOSIM_REQUIRE_CPU_ONLY=1`.
- **`.gitignore` Hygiene:** Excludes `.venv*`, `models/**/*.pt`, `models/**/*.pth`, `models/**/*.gguf`, `research/samples/`, `research/datasets/`, `knowledge/ag_kg.sqlite`, `var/`, and credentials.
- **License Compatibility:** Application code MIT / Apache 2.0; `Qwen/Qwen3.5-2B` Apache 2.0; external dataset & source attributions preserved in `knowledge/rag/source_registry.json`.
