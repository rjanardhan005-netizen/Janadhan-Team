# PhytoSim AI — Agricultural Fieldwork, Research & Model-Ready Platform

[![CI](https://github.com/OWNER/PhytoSim-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/PhytoSim-AI/actions/workflows/ci.yml)

**PhytoSim AI** is an offline-first, CPU-runnable web application and research platform for crop health fieldwork, multi-tenant farm/field record management, leaf image intake and quality screening, environmental & soil monitoring, illustrative disease progression simulation, bibliographic agricultural search, and modular AI model integration.

> **Release Scope (Model-Independent Foundation):** This GitHub release includes the complete Next.js + FastAPI + SQLite/PostgreSQL application, security controls, versioned model contracts (`CVDDM`, `MCCE`, `AKM`, `DPSM`), and preserved evaluation benchmarks—**without** requiring PyTorch, TensorFlow, CUDA, GPU hardware, Ollama, LM Studio, or trained model weights. All four AI inference adapters ship safely **disabled by default** (`available: false`, `status: "unavailable"`) until weights are attached in a subsequent model release.

---

## Research Objectives

1. **CVDDM (Vision):** Dual-track leaf disease classification (108 fine-grained crop-disease classes & 39 Track-1 classes) with 5-stage ordinal severity estimation.
2. **MCCE (Multimodal Cause Analysis):** Environmental and soil feature fusion (`temperature_c`, `humidity_pct`, `rainfall_mm_24h`, `soil_moisture_vwc_pct`, `pH`, `N/P/K`) with explicit missing-modality masking.
3. **AKM (Agricultural Knowledge Model):** Grounded agricultural Q&A and citation-backed retrieval across 13 crops.
4. **DPSM (Disease Progression Simulation):** Context-dependent disease trajectory modeling benchmarked transparently against persistence baselines.

---

## System Architecture

```mermaid
flowchart LR
    UI["Next.js 16 Static Frontend (33+ Routes)"] --> API["FastAPI Backend + Security Middleware"]
    API --> DB["SQLite (Default) / PostgreSQL + Alembic"]
    API --> FTS["SQLite FTS5 Knowledge Index (646 Citations)"]
    API --> IMG["Pillow Image Intake (EXIF Strip + JPEG Re-encode)"]
    API --> WX["Open-Meteo Weather + Local Cache Fallback"]
    API --> GW["Versioned Model Gateway (Disabled by Default)"]
    GW -.-> CVDDM["CVDDM Adapter Contract v1.0"]
    GW -.-> MCCE["MCCE Adapter Contract v1.0"]
    GW -.-> AKM["AKM Adapter Contract v1.0"]
    GW -.-> DPSM["DPSM Adapter Contract v1.0"]
```

---

## Application Screenshots

| Desktop Authenticated Dashboard | Mobile Navigation (`390 × 844` Emulation) |
|---|---|
| ![PhytoSim Desktop Dashboard](validation/dashboard.png) | ![PhytoSim Mobile View](validation/mobile.png) |

---

## Implemented Non-Model Functionality

- **Authentication & Security:** Registration (non-enumerating), login (constant-time `scrypt` + per-IP & per-account throttling), single-use recovery key rotation, server-side `HttpOnly` / `SameSite=Strict` sessions, CSRF origin+scheme validation, CSP & `X-Frame-Options: DENY`.
- **Farm & Field Management:** Multi-tenant farm/field/crop/planting records, interactive offline SVG polygon field boundary drawing (`map`), irrigation & fertilizer logs.
- **Image Scanner & Intake:** Multi-image upload/camera intake, resize, crop, EXIF stripping, brightness & edge-variation quality metrics, SHA-256 deduplication, scan history.
- **Soil & Environment:** Unit/range-validated manual soil & weather entry, atomic CSV import with rollback, Open-Meteo 72-hour forecast & historical archive with local cache/offline fallback.
- **Planning & Illustrative Simulator:** Manual risk assessments, treatment & prevention plans, deterministic illustrative progression simulator (clearly labeled non-predictive).
- **Knowledge Library & Research:** 646 indexed bibliographic references across 13 crops and 114 crop–catalog-label pairs, private reference imports, experiment/metric/confusion-matrix registers, archived DINO CVDDM & DPSM results.
- **Reporting, Backup & Admin:** Synchronous & queued PDF/CSV/JSON exports, SHA-256-verified ZIP backup & restore, role-restricted admin & audit logs.

### Supported Crops (13)

`apple` · `chilli` · `corn` · `cotton` · `grape` · `groundnut` · `orange` · `peach` · `potato` · `rice` · `soybean` · `strawberry` · `tomato`

---

## Installation & Startup (CPU-Only, No AI Weights Required)

### Windows Quick Start

```bat
SETUP_PHYTOSIM.bat
START_PHYTOSIM.bat
```

### Manual Setup (Windows / Linux / macOS)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
npm ci
npm run build
alembic upgrade head
uvicorn backend.main:app --host 127.0.0.1 --port 8974
```

Open `http://127.0.0.1:8974/dashboard/` in your browser. See [DEPLOYMENT.md](DEPLOYMENT.md) and [USER_MANUAL.md](USER_MANUAL.md) for backup, restore, and `.env.example` options.

---

## Verification Results

| Check | Result | Notes |
|---|---|---|
| Backend & Operations `pytest` | **11 / 11 passed** | Contracts, multi-tenant API, Windows launcher, backup/restore |
| Security Audit (`scripts/security_audit.py`) | **21 groups, 66 / 66 passed** | Auth timing, enumeration, CSRF, CSP/XFO, upload safety, throttling |
| Browser E2E (`npx playwright test`) | **3 / 3 passed** | Microsoft Edge desktop + mobile emulation + axe WCAG checks |
| TypeScript (`npx tsc --noEmit`) | **0 errors** | Clean strict type check |
| Clean-Directory Installation | **Verified** | Fresh install, DB init, `/api/health`, auth, backup/restore |

---

## Scientific Limitations & Future Model Integration

- **No Live Inference in This Release:** `CVDDM`, `MCCE`, `AKM`, and `DPSM` return `available: false` (`ADAPTER_NOT_INSTALLED`). Disease/severity predictions are never fabricated.
- **Illustrative Simulator:** The built-in simulator solves a deterministic recurrence with user-supplied parameters and is not a calibrated field forecast.
- **Archived Benchmarks (`research/`):** Preserved DINO CVDDM (`94.5209%` 108-class accuracy) and DPSM held-site-season metrics (noting persistence outperforms fitted Markov on short-interval next-visit RMSE).
- **Future Model Integration:** See [`models/README.md`](models/README.md), [`MODEL_INTEGRATION_GUIDE.md`](MODEL_INTEGRATION_GUIDE.md), and [`MODEL_INTEGRATION_ROADMAP.md`](MODEL_INTEGRATION_ROADMAP.md).

---

## Citation & Licensing

See [`CITATION.cff`](CITATION.cff) for citation metadata.

- **Application Software License:** Dual-licensed under your choice of **MIT** ([`LICENSE-MIT`](LICENSE-MIT)) or **Apache-2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)) — see [`LICENSE`](LICENSE) (`SPDX-License-Identifier: MIT OR Apache-2.0`).
- **Third-Party Metadata & Future Models:** Bibliographic metadata in `resources/references.json` and archived summaries in `research/` retain their respective source attributions; future trained AI model weights and datasets distributed separately remain subject to their respective upstream model and dataset licenses.
