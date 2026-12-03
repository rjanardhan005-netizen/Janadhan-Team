# GitHub Release Readiness Checklist — PhytoSim AI

**Target Repository:** `./PhytoSim-AI` (standalone release directory)
**Recommended Initial Visibility:** **Private** (until upstream dataset/model licensing and publication approvals are finalized)

## Readiness Gates

| Gate | Status | Evidence |
|---|---|---|
| Clean standalone workspace separated from research/weights | **PASS** | `PhytoSim-AI/` created independently of `runs/`, `data/`, `models/*.pt`, `Frameforge/`, `DiscoveryLab/` |
| Comprehensive `.gitignore` & `.gitattributes` | **PASS** | Excludes `.venv/`, `node_modules/`, `.next/`, `out/`, `var/`, `backups/`, `*.pt`, `*.pth`, `*.safetensors`, `*.gguf`, `*.onnx`, `*.sqlite*`, `.env` |
| Model-independent CPU-only backend tests | **PASS** | `pytest tests/test_contracts.py tests/test_fieldwork.py` passed (`10/10`) without `torch`/`tensorflow`/`ollama` |
| Windows launcher, backup & restore round-trip | **PASS** | `pytest tests/test_operations.py` passed (`1/1`) |
| Security audit (`scripts/security_audit.py`) | **PASS** | 21 control groups, 66/66 assertions passed (`SECURITY_VALIDATION.json`) |
| Frontend TypeScript & Browser E2E + WCAG | **PASS** | `npx tsc --noEmit` (0 errors); Playwright Edge E2E `3/3` passed |
| GitHub Actions CI & templates configured | **PASS** | `.github/workflows/ci.yml`, `ISSUE_TEMPLATE/`, `PULL_REQUEST_TEMPLATE.md` |
| Versioned model manifests & disabled-by-default contracts | **PASS** | `models/{cvddm,mcce,akm,dpsm,baselines}/manifest.json` |
| Preserved research provenance & SHA-256 verification | **PASS** | `research/benchmarks/cvddm_eval_test.json` & `research/evaluation/dpsm_v2_held_site_season.json` |
| Zero secrets, private DBs, or weights staged in Git | **PASS** | Verified via pre-push file & secret scan |
