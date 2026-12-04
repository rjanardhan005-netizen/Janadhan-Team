# PhytoSim AI — Dataset Index

**Consolidated Manifests:** `PhytoSim-AI/datasets/manifests/` (25 files)  
**Self-Contained Audit Samples:** `PhytoSim-AI/research/samples/` (26 real images across all 13 crops)  
**Original Raw & Processed Storage:** `C:\Users\Janardhan\Desktop\Project\data\` (preserved in-place due to 10.82 GB free disk space on `C:\`)

---

## 1. Core Dataset Inventory
- **Processed Image Records:** `94,072` records across `13` crops and `108` (crop, disease) classes.
- **Held-Out Classification Test Split:** `12,940` images (Track 2: 108 classes; Track 1: 39 PlantVillage-comparable classes with `8,617` images).
- **5-Stage CORAL Severity Subset:** `3,362` held-out severity-annotated images (subset coverage; many single-leaf classes lack 0–4 severity labels).
- **13 Supported Crops:** `apple`, `chilli`, `corn`, `cotton`, `grape`, `groundnut`, `orange`, `peach`, `potato`, `rice`, `soybean`, `strawberry`, `tomato`.

## 2. Manifests & Calibration Files (`datasets/manifests/` & `research/manifests/`)
- `datasets/manifests/` — original split manifests, crop/class mappings, and severity discovery manifests (`severity_annotations.csv`, `severity_env_dpsm_discovery.json`).
- `research/manifests/taxonomy.json`, `class_stats.json` — class counts and taxonomy alignment.
- `research/manifests/dpsm_literature_calibration.json`, `dpsm_progression_studies.csv`, `dpsm_validation_audit.json` — Corteva potato late blight progression calibration (`15` held-out site-seasons).
- `research/samples/samples_manifest.json` — 26 real test images (1 diseased + 1 healthy per each of the 13 crops).

## 3. Agricultural Knowledge Datasets (`knowledge/` & `resources/`)
- `knowledge/rag/documents.jsonl` — `2,925` curated agricultural documents covering all `13` crops and `108` composite classes across `14` topics (`coverage.json`).
- `knowledge/rag_v4/knowledge.sqlite` + `faiss_384.index` — `3,481` chunked agricultural records across `36` crops (`rag_v4_stats.json`).
- `knowledge/ag_kg.sqlite` — unified disk-backed SQLite Knowledge Graph (`6,425` docs, `853` entities, `2,170` relations).
- `resources/references.json` — `646` deterministic treatment/prevention references across `13` crops and `114` catalog pairs.
