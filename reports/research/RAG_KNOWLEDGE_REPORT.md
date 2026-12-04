# PhytoSim AI — Authoritative RAG Knowledge & Retrieval Report

**Generated:** 2026-11-30 21:13:16
**Knowledge Records (`data/rag/documents.jsonl`):** `2,925` atomic chunks (`~40-130` words each to fit AKM `context=256` tokens)
**Crop & Composite Class Coverage:** `13/13` crops | `108/108` composite `(crop, disease)` classes
**Missing Composite Classes:** `0` (`[]`)

---

## 1. Corpus Separation & Anti-Contamination Verification

- **Corpus A (AKM Pretraining):** `data/processed/text/pretrain_{train,val,eval}.jsonl` (`60,529,417` BPE-8192 tokens across `163,192` chunks — untouched).
- **Corpus B (AKM SFT):** `data/processed/text/sft_{train,val,eval}.jsonl` (`3,882,726` BPE-8192 tokens across `33,887` pairs — untouched).
- **Corpus C (RAG Evidence Database):** `data/rag/documents.jsonl` (`0` overlap with `4,164,116` 48-word Pretrain/SFT shingles + `194,479` full-doc SHA-256 hashes; NOT double-counted in `text_stats.json` training token totals).
  - Filtered duplicates / overlaps during build: `{"overlap_with_pretrain_or_sft": 538, "internal_duplicate": 12}`
- **Corpus D (Independent Evaluation Set):** `data/rag/eval_questions.jsonl` (`positive_queries=65` + `unsupported_queries=5`, verified `0` overlap with Pretrain/SFT).

## 2. Local CPU Retrieval Architecture & AKM Integration

- **Dense Embeddings:** `BAAI/bge-small-en-v1.5` (`384-d` L2-normalized CLS pooling, pure PyTorch CPU via `scripts/data/bge_embedder.py`, avoiding `.venv` `transformers`/`tokenizers==0.22.2` pin conflict; GPU stays 100% free for Codex training).
- **Vector Index:** `FAISS` CPU `IndexFlatIP` (`data/rag/index/faiss_bge_small.index`).
- **Lexical Index:** Okapi `BM25` (`k1=1.5`, `b=0.75`) saved to `data/rag/index/bm25_index.json.gz`.
- **Hybrid Fusion & Metadata Filtering:** `0.65 * dense + 0.35 * (bm25 / (bm25 + 15.0))` + metadata filter (`crop`, `disease`, `topic`), source citation tracking, and relevance-threshold unsupported-answer rejection (`scripts/data/phytosim_rag.py`).
- **Independent Eval Benchmark Results:** `Recall@1 = 0.1692` | `Recall@3 = 0.6000` | `Unsupported Rejection Rate = 1.0000`

## 3. Source Attribution (`data/rag/source_registry.json`)

| Source Organization | Documents | License |
| :--- | ---: | :--- |
| UC IPM (UC ANR) | 1,646 | UC ANR Public Educational Resource (non-commercial research) |
| Europe PMC / Peer-Reviewed Journal | 404 | PubMed/Europe PMC Indexed Abstract (Fair Research Citation) |
| Clemson Cooperative Extension HGIC | 297 | Public University Extension Educational Resource |
| Cornell University Cooperative Extension | 293 | Public University Extension Educational Resource |
| CGIAR IRRI Rice Knowledge Bank | 190 | CC-BY-NC-SA-4.0 / CGIAR Open Access |
| University of Georgia Cooperative Extension | 83 | Public University Extension Open Educational Resource |
| FAO Plant Production and Protection | 3 | CC-BY-NC-SA-3.0 IGO (FAO Open Access) |
| Zenodo Empirical Field Archive (zenodo_6352735) | 1 | CC-BY-4.0 |
| Zenodo Empirical Field Archive (zenodo_5521310_potato_rpi_1to8dpi) | 1 | CC-BY-4.0 |
| Zenodo Empirical Field Archive (zenodo_6520484_leaf_intensity) | 1 | CC-BY-4.0 |
| Zenodo Empirical Field Archive (zenodo_6520484_leaf_freq) | 1 | CC-BY-4.0 |
| Zenodo Empirical Field Archive (zenodo_15077508_downy_mildew) | 1 | CC-BY-4.0 |
| Zenodo Empirical Field Archive (zenodo_15077508_powdery_mildew) | 1 | CC-BY-4.0 |
| Zenodo Empirical Field Archive (zenodo_5011313_corn_fungicide) | 1 | CC-ZERO |
| Zenodo Empirical Field Archive (zenodo_15081264_soybean_rust) | 1 | CC-BY-4.0 |
| Zenodo Empirical Field Archive (zenodo_4976364_soybean_rust_ril) | 1 | CC-ZERO |

## 4. Topic & Per-Crop Distribution (`data/rag/coverage.json`)

| Crop | Documents | Topic | Documents |
| :--- | ---: | :--- | ---: |
| `apple` | 188 | `biological_treatment` | 308 |
| `chilli` | 157 | `chemical_treatment` | 308 |
| `corn` | 97 | `differential_diagnosis` | 40 |
| `cotton` | 161 | `disease_progression` | 27 |
| `general` | 3 | `growth_stages` | 100 |
| `grape` | 244 | `integrated_pest_management` | 168 |
| `groundnut` | 26 | `nutrient_deficiency` | 222 |
| `orange` | 374 | `overview` | 272 |
| `peach` | 412 | `pathogen_lifecycle` | 45 |
| `potato` | 99 | `prevention` | 125 |
| `rice` | 268 | `severity_assessment` | 15 |
| `soybean` | 95 | `soil_weather_requirements` | 252 |
| `strawberry` | 246 | `symptoms` | 90 |
| `tomato` | 555 | `treatment_safety_restrictions` | 953 |