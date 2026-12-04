# PhytoSim AI — Final Data Quality, Deduplication & Leakage Audit

**Audit Timestamp:** 2026-11-30 21:13:16
**Storage Check:** Free disk = `72.97 GiB` (`78.35 GB`) — comfortably satisfies `>= 20 GB` free floor.
**Snapshot Integrity:** Verified `v3` image manifests (`94,072` images) and `v2` text splits (`64,412,143` tokens) preserved untouched; new candidate acquisitions staged separately under `data/staged/`.

---

## 1. Core Training & Evaluation Snapshots (Verified)

- **Vision (`v3`, `data/manifests/images_*.csv`):** `94,072` valid RGB images (`train=68,203`, `val=12,929`, `test=12,940`), `13/13` crops, `108` classes, `4,202` duplicates/corrupt files rejected, `77,632` perceptual Union-Find `dup_group_id` clusters (`Hamming <= 4`). Verified zero cross-split leakage via `scripts/train/adapt.py` + `src/phytosim/validation.py`.
- **Severity Coverage:** `1,636` genuine source-graded samples (`{"cotton": 191, "rice": 1445}`) covering all 4 Codex grades (`{"critical": 139, "mild": 810, "moderate": 424, "severe": 263}`). Remaining `11/13` crops remain unannotated (`null`) rather than fabricated.
- **AKM Pretraining + SFT (`v2`, `data/processed/text/`):** `64,412,143` BPE-8192 tokens (`60,529,417` pretrain + `3,882,726` SFT QA), zero 48-word overlap across splits or stages.
- **RAG Evidence Base (`data/rag/documents.jsonl`):** `2,925` authoritative chunks (`108/108` classes), `16` source organizations, zero overlap with Pretrain/SFT.

## 2. Newly Staged Datasets Audit (`data/staged/staged_v4_audit.json`)

| Staged Source | License | Disk Count | Audited Sample | Exact/Near-Dup vs `v3` | Unique Valid New | Status & Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `Zenodo_ASDID_Soybean_7304859_Unused` | CC0 / CC-BY-4.0 | 269 | 269 | 190 | 79 | Staged separately (`v3` untouched) |
| `Mendeley_MultiFruit6D_fhbvmpcyy2` | CC0 / CC-BY-4.0 | 9,858 | 9,858 | 2,326 | 7,532 | Staged separately (`v3` untouched) |
| `Mendeley_TriCrop_m4m6j2tjfj` | CC0 / CC-BY-4.0 | 9,541 | 9,541 | 969 | 8,572 | Staged separately (`v3` untouched) |
| `HF_AgML_Soybean_Brazil` | CC-BY-4.0 | 6,410 (parquet) | Schema checked | — | — | Labels `['Caterpillar', 'Diabrotica speciosa', 'Healthy']`; kept staged to preserve 108-class taxonomy stability |

## 3. DPSM Empirical Trial & Longitudinal Inventory (`data/manifests/dpsm_progression_studies.csv`)

Total empirical trial summaries: **`9`** (spanning `potato`, `apple`, `grape`, `corn`, `soybean`, plus `data/raw/dpsm/zenodo_8226344/` Corn temporal NDVI/nitrogen progression `859` rows and `zenodo_17242190/` Groundnut field counts):

| Study ID | Crop | Disease | Observations | Untreated Daily Slope | Treatment Relief | Mean AUDPC (Untreated) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `zenodo_6352735` | `potato` | `late_blight` | 127,034 | 0.01695 | 0.4899 | — |
| `zenodo_5521310_potato_rpi_1to8dpi` | `potato` | `late_blight` | 1,061 | 0.08478 | — | — |
| `zenodo_6520484_leaf_intensity` | `apple` | `apple_scab` | 315 | 0.00378 | 0.9115 | — |
| `zenodo_6520484_leaf_freq` | `apple` | `apple_scab` | 1,165 | 0.00644 | 0.7096 | — |
| `zenodo_15077508_downy_mildew` | `grape` | `downy_mildew` | 40 | — | 0.7451 | 3.852 |
| `zenodo_15077508_powdery_mildew` | `grape` | `powdery_mildew` | 40 | — | 0.9552 | 2.874 |
| `zenodo_5011313_corn_fungicide` | `corn` | `foliar_blights_meta` | 392 | — | 0.3573 | — |
| `zenodo_15081264_soybean_rust` | `soybean` | `soybean_rust` | 36 | 0.00908 | — | 90.21 |
| `zenodo_4976364_soybean_rust_ril` | `soybean` | `soybean_rust` | 240 | — | — | 913.87 |

## 4. Documented Limitations & Unresolved Scientific Gaps

1. **Severity Coverage (2/13 Crops Annotated):** Genuine field severity annotations exist for `rice` (`1,445`) and `cotton` (`191`). Open repositories audited for remaining 11 crops either lacked per-image labels (`Zenodo 22059910`, `Mendeley 86s4jzj2m4`), consisted of augmented `PlantVillage` duplicates (`BaxaDE/tomato-disease-dataset`), or contained synthetic/non-foliar-mask data (`Zenodo 18659728`, `PlantSeg`).
2. **Paired Environmental (`ENV`) Telemetry Gap:** Zero open-access public image pathology datasets contain paired in-situ soil NPK, pH, moisture, and weather observations per image (`Mendeley dwtn3c6w6p` contains JPGs only; `Zenodo 13346022` contains standalone sensor timestamps only). MCCE fusion branch requires controlled field collection before empirical calibration.
3. **Minority Classes (<100 Images):** `17` minority classes remain under `100` samples in `v3`; staged `Zenodo_ASDID_Soybean_7304859_Unused` supplies `+79` unique verified `cercospora_leaf_blight` + `soybean_rust` images ready for optional `v4` merge.
4. **External Manuscript Pending Inspection:** No `.pdf`/`.docx`/`.tex` manuscript file exists inside `c:\Users\Janardhan\Desktop\Project`; external document verification awaits file placement or read authorization.

## 5. Directory Storage Breakdown

- `data/raw/`: `26617.12 MiB`
- `data/staged/`: `3506.27 MiB`
- `data/processed/images/`: `4840.13 MiB`
- `data/processed/text/`: `309.43 MiB`
- `data/rag/`: `136.55 MiB`
- `data/manifests/`: `150.91 MiB`