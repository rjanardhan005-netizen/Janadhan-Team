# PhytoSim AI — Dataset Engineering Report

**Generated:** 2026-11-30 21:13:16
**Disk Usage:** `data/raw/` = `27.91 GB` | `data/processed/images/` = `5.08 GB` | `data/processed/text/` = `0.32 GB` | Free disk = `78.35 GB`

---

## 1. Image Dataset Summary

- **Total Usable Images:** `94,072`
- **Rejected / Deduplicated Images:** `4,202` (`{"exact_sha256_duplicate": 4073, "exact_rgb_duplicate": 76, "blank_or_uniform": 1, "too_small:24x24": 2, "too_small:31x31": 2, "too_small:19x19": 2, "too_small:30x30": 1, "too_small:23x23": 1, "too_small:28x28": 1, "too_small:17x17": 1, "too_small:29x29": 1, "too_small:26x26": 2, "corrupt:MemoryError": 2, "exact_duplicate": 37}`)
- **Unique Perceptual Groups (`dup_group_id`):** `77,632`
- **Crop Coverage:** `13/13` target crops
- **Composite `(crop, disease)` Classes:** `108`
- **Split Counts (Grouped Stratified 70/15/15):** `train` = `68,203`, `val` = `12,929`, `test` = `12,940`
- **Genuine Severity Annotations:** `1,636` (`{"critical": 139, "mild": 810, "moderate": 424, "severe": 263}` across crops `{"cotton": 191, "rice": 1445}` from `Mendeley_Cotton_Severity` `10.17632/74jsdxtmx2.3` and `Mendeley_Rice_Sheath_Severity` `10.17632/489spnkhp5.1`, `severity_kind=source_grade`; unannotated samples kept empty/`null`)
- **Class Imbalance Ratio (max/min):** `1387.5x` (max `5,550`, min `4`)

### Crop Coverage & Disease Classes

| Crop | Images | Disease Classes (Count) |
| :--- | ---: | :--- |
| `apple` | 5,496 | 7 (apple_scab, black_rot, cedar_apple_rust, complex_disease, frog_eye_leaf_spot, healthy, powdery_mildew) |
| `chilli` | 11,218 | 8 (bacterial_spot, cercospora_leaf_spot, healthy, mites_and_thrips, nutrient_deficiency, powdery_mildew, spot, yellow_leaf) |
| `corn` | 8,722 | 9 (abiotic_stress, aphids_p, common_rust, curvularia_leaf_spot, fall_armyworm, gray_leaf_spot, healthy, maize_stripe, northern_leaf_blight) |
| `cotton` | 4,261 | 10 (alternaria_leaf_spot, bacterial_blight, fusarium_wilt, healthy, herbicide_damage, jassid_damage, leaf_curl_virus, leaf_reddening, leaf_variegation, verticillium_wilt) |
| `grape` | 7,123 | 7 (bacterial_leaf_spot, black_rot, downy_mildew, esca_black_measles, healthy, isariopsis_leaf_spot, powdery_mildew) |
| `groundnut` | 1,695 | 5 (alternaria_leaf_spot, healthy, leaf_spot, rosette, rust) |
| `orange` | 6,460 | 12 (citrus_leafminer, greasy_spot, healthy, huanglongbing, iron_deficiency, magnesium_deficiency, manganese_deficiency, nitrogen_deficiency, red_scale, red_scale_sequelae, texas_mite, zinc_deficiency) |
| `peach` | 2,768 | 2 (bacterial_spot, healthy) |
| `potato` | 5,388 | 8 (bacterial_disease, early_blight, fungal_disease, healthy, late_blight, nematode, pest_damage, viral_disease) |
| `rice` | 10,177 | 10 (bacterial_blight, brown_spot, healthy, insect_damage, leaf_blast, leaf_scald, rice_leaffolder, rice_stripe, sheath_blight, tungro) |
| `soybean` | 5,621 | 5 (bacterial_blight, cercospora_leaf_blight, healthy, soybean_rust, sudden_death_syndrome) |
| `strawberry` | 2,468 | 6 (dark_spot, drought_stress, fruit_rot, healthy, leaf_scorch, powdery_mildew) |
| `tomato` | 22,675 | 19 (alternaria_and_mite, bacterial_spot, bacterial_wilt, blossom_end_rot, early_blight, fusarium_wilt, healthy, late_blight, leaf_mold, leafminer, mosaic_virus, nutrient_excess, pod_borer, septoria_leaf_spot, spider_mites, sunburn, target_spot, viral_disease, yellow_leaf_curl_virus) |

### Source Attribution & Counts

| Source Dataset | Valid Images |
| :--- | ---: |
| `PlantVillage` | 48,670 |
| `HF_AgML_TOM2024` | 8,288 |
| `Zenodo_Chili_Yellow` | 6,558 |
| `HF_AgML_Rice_India` | 4,752 |
| `HF_AgML_Potato` | 3,021 |
| `HF_AgML_Rice_BD` | 2,717 |
| `HF_AgML_Grape` | 2,393 |
| `PlantDoc` | 2,135 |
| `HF_AgML_Cotton_BD2` | 2,132 |
| `HF_Apple_PP2021` | 2,060 |
| `HF_AgML_Groundnut` | 1,695 |
| `Mendeley_Rice_Sheath_Severity` | 1,602 |
| `Zenodo_Chili_Cercospora` | 1,522 |
| `HF_AgML_Cotton` | 1,149 |
| `HF_AgML_Dhan_Shomadhan` | 1,106 |
| `Mendeley_Cotton_Severity` | 980 |
| `Zenodo_CitrusUAT` | 953 |
| `Zenodo_SmartBerry` | 807 |
| `Zenodo_FieldVitis` | 535 |
| `HF_AgML_COLD_Chili` | 531 |
| `Mendeley_Soybean_Disease` | 466 |

### Minority Classes (< 100 Images)

| Class (`crop__disease`) | Count |
| :--- | ---: |
| `corn__aphids_p` | 4 |
| `tomato__alternaria_and_mite` | 8 |
| `tomato__fusarium_wilt` | 18 |
| `tomato__leafminer` | 19 |
| `orange__manganese_deficiency` | 30 |
| `orange__red_scale` | 30 |
| `tomato__nutrient_excess` | 42 |
| `tomato__sunburn` | 49 |
| `orange__nitrogen_deficiency` | 50 |
| `potato__nematode` | 67 |
| `chilli__spot` | 71 |
| `strawberry__fruit_rot` | 73 |
| `corn__abiotic_stress` | 76 |
| `soybean__cercospora_leaf_blight` | 79 |
| `soybean__soybean_rust` | 92 |
| `groundnut__rosette` | 95 |
| `soybean__bacterial_blight` | 95 |

## 2. Agricultural Transformer Text Corpus Summary

- **Tokenizer Used:** `data\manifests\akm_bpe_8192.tokenizer.json` (vocab `8192`)
- **Clean Processed JSONL Size:** `309.43 MB`
- **Combined Tokens (BPE-8192):** `64,412,143` (`42,280,588` words)
- **Pretraining Splits:** `train` = `143,631` (`53,264,336` tok) | `val` = `9,900` (`3,688,016` tok) | `eval` = `9,661` (`3,577,065` tok)
- **SFT QA Splits:** `train` = `28,466` (`3,260,286` tok) | `val` = `2,710` (`310,229` tok) | `eval` = `2,711` (`312,211` tok)

### Text Token Attribution by Source

| Source | Tokens (BPE-8192) |
| :--- | ---: |
| `BAAI/IndustryCorpus_agriculture` | 60,091,967 |
| `manifesta/verified-agronomy-17k` | 2,849,464 |
| `talhakk/agriculture-qa` | 901,560 |
| `wikipedia_en` | 437,450 |
| `KisanVaani/agriculture-qa-english-only` | 131,702 |

### 13-Crop Mention Coverage in Text Corpus

| Crop | Records Mentioning Crop |
| :--- | ---: |
| `apple` | 2,310 |
| `chilli` | 1,562 |
| `corn` | 19,465 |
| `cotton` | 5,026 |
| `grape` | 1,969 |
| `groundnut` | 963 |
| `orange` | 3,793 |
| `peach` | 617 |
| `potato` | 4,056 |
| `rice` | 9,039 |
| `soybean` | 5,317 |
| `strawberry` | 765 |
| `tomato` | 3,446 |

## 3. Severity, Paired Environmental & DPSM Trial Audits

- **Severity Ground Truth:** `1,636` genuine source-graded field images across `{"cotton": 191, "rice": 1445}` (`Mendeley_Cotton_Severity` `10.17632/74jsdxtmx2.3` & `Mendeley_Rice_Sheath_Severity` `10.17632/489spnkhp5.1`). Four other external candidates were audited on raw bits and excluded from supervised ground truth: `BaxaDE/tomato-disease-dataset` (`1,921/2,404` exact SHA-256 overlap with `PlantVillage` + `483` PlantVillage flip/rotation augmentations), `Zenodo 22059910` (1,561 Potato Late Blight field images with zero per-image annotation CSV), `Mendeley 86s4jzj2m4` (Rice bounding-box localization only, no severity labels), and `Zenodo 18659728` (synthetic Apple segmentation masks).
- **Paired Environmental Data Gap:** Inspected candidates `Mendeley dwtn3c6w6p` (Rice Leaf Diseases — ZIP contains `4,684` `.jpg` images only, no weather CSV despite description), `Zenodo 13346022` (`smart_agriculture_monitoring_dataset.xlsx` — 100 timestamped sensor rows with no plant pathology labels), and `Zenodo 11366485` (medical/human data). Confirmed **zero verified public open-access datasets pair per-image leaf pathology with simultaneous NPK soil + microclimate telemetry (`ENV`)**.
- **DPSM Empirical Calibration References:** `9` open-licensed (`CC-BY-4.0` / `CC0`) empirical field summaries extracted from 5 downloaded Zenodo trial archives (`129,022` trial observations across `potato`, `apple`, `grape`, `corn`, `soybean`) stored in `data/manifests/dpsm_progression_studies.csv` and detailed in [DPSM_CALIBRATION_LITERATURE.md](file:///c:/Users/Janardhan/Desktop/Project/reports/DPSM_CALIBRATION_LITERATURE.md).

## 4. Streamlit Application

- Implemented [app/streamlit_app.py](file:///c:/Users/Janardhan/Desktop/Project/app/streamlit_app.py) wired to `phytosim.inference.Predictor` (`diagnose`, `complete`), `phytosim.simulation.simulate`, held-out `sft_eval.jsonl` lookup, DPSM empirical presets, and live dataset explorer.
- Smoke-tested with `streamlit.testing.v1.AppTest` (`0` exceptions).
