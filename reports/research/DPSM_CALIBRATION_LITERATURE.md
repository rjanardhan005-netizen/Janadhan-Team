# PhytoSim AI — DPSM Empirical Reference & Literature Summary

> **Important Epistemological Notice:** `phytosim.simulation.simulate` (`src/phytosim/simulation.py`) is an **uncalibrated Monte Carlo stochastic scenario simulator** parameterized by explicit user inputs (`initial`, `days`, `daily_change`, `treatment_relief`, `uncertainty`). The open-licensed field datasets below provide verified **empirical baseline presets** and **experimental conditions** extracted directly from public raw trial archives (`data/manifests/dpsm_progression_studies.csv`, `data/manifests/dpsm_literature_calibration.json`) and indexed in the Streamlit DPSM tab—not a fitted weather-driven mechanistic epidemiological model.

---

## 1. Empirical Field Trial & Meta-Analysis Datasets (Downloaded & Computed)

All 7 raw datasets below (`9` empirical parameter summaries covering `130,323` observations) are stored locally under `data/raw/dpsm/` with original metadata JSONs and citations preserved, and passed unit/time/arm validation (`data/manifests/dpsm_validation_audit.json`, `all_units_valid: true`).

| Study ID | Crop | Disease (Pathogen) | License & Primary DOI | Related Paper DOI | Observations | Untreated Daily Change (fraction/day) | Untreated Final Sev | Treated Final Sev | Treatment Relief Fraction | Mean AUDPC (Untreated / Treated) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `zenodo_6352735` | `potato` | `late_blight` (*Phytophthora infestans*) | `CC-BY-4.0` • `10.5281/zenodo.6352735` | — | 127,034 | `0.01695 ± 0.00821` | `0.9190` | `0.3863` | `0.4899` | — |
| `zenodo_5521310_potato_rpi_1to8dpi` | `potato` | `late_blight` (*Phytophthora infestans*) | `CC-BY-4.0` • `10.5281/zenodo.5521310` | `10.3390/plants11101319` | 1,061 | `0.08478` | `0.5091` | — | — | — |
| `zenodo_6520484_leaf_intensity` | `apple` | `apple_scab` (*Venturia inaequalis*) | `CC-BY-4.0` • `10.5281/zenodo.6520484` | — | 315 | `0.00378 ± 0.00425` | `0.2979` | `0.0250` | `0.9115` | — |
| `zenodo_6520484_leaf_freq` | `apple` | `apple_scab` (*Venturia inaequalis*) | `CC-BY-4.0` • `10.5281/zenodo.6520484` | — | 1,165 | `0.00644 ± 0.00937` | `0.6123` | `0.1897` | `0.7096` | — |
| `zenodo_15077508_downy_mildew` | `grape` | `downy_mildew` (*Plasmopara viticola*) | `CC-BY-4.0` • `10.5281/zenodo.15077508` | `10.3390/agronomy13122959` | 40 | — | `0.1159` | `0.0295` | `0.7451` | `3.852 / 0.9223` |
| `zenodo_15077508_powdery_mildew` | `grape` | `powdery_mildew` (*Erysiphe necator*) | `CC-BY-4.0` • `10.5281/zenodo.15077508` | `10.3390/agronomy13122959` | 40 | — | `0.0153` | `0.0007` | `0.9552` | `2.874 / 0.2573` |
| `zenodo_5011313_corn_fungicide` | `corn` | `foliar_blights_meta` (*E. turcicum* / *C. zeae-maydis*) | `CC0` • `10.5061/dryad.2463f63` | `10.1371/journal.pone.0217510` | 392 | — | `0.2185` | `0.1580` | `0.3573` | — |
| `zenodo_15081264_soybean_rust` | `soybean` | `soybean_rust` (*Phakopsora pachyrhizi*) | `CC-BY-4.0` • `10.5281/zenodo.15081264` | — | 36 | `0.00908 ± 0.00303` | `0.3493` | — | — | `90.21 / —` |
| `zenodo_4976364_soybean_rust_ril` | `soybean` | `soybean_rust` (*Phakopsora pachyrhizi*) | `CC0` • `10.5061/dryad.42n54` (Zenodo `4976364`) | — | 240 | — | — | — | — | `913.87 / —` |

### Experimental Conditions & Measurement Notes

1. **Potato Late Blight (`zenodo_6352735`):** 18 UK & Ireland field fungicide trials (8 grouped trial IDs, 2013–2017) with repeated-measure foliar blight ratings (0–100%; `11,684` control vs `115,350` treated observations). Untreated daily change is the mean plot progression slope across observation dates; treatment relief is averaged over end-date untreated-vs-treated plot comparisons.
2. **Potato Late Blight *Rpi* Lines (`zenodo_5521310` / *Plants* 2022):** Controlled in-vitro detached-plantlet daily progression (`1 dpi` to `8 dpi`, `0–8` lesion/mycelia ordinal scale per workbook `Info` sheet, normalized by `/8`) across `1,061` complete isolate-genotype trajectories (`1,080` rows total, `0` chemical fungicide arms).
3. **Apple Scab (`zenodo_6520484`):** 89 European BASF field fungicide trials (69 unique trial IDs, 2008–2018) across `LEAF_INTENSITY` (`315` obs) and `LEAF_FREQ` (`1,165` obs, `0–100%`; `370` control vs `1,110` treated observations).
4. **Grapevine Downy & Powdery Mildew (`zenodo_15077508` / *Agronomy* 2023):** 3-year Italian vineyard trials (2020–2022) pairing phenological BBCH stage progression (`BBCH 69–89`), infection-risk weather triggers (`Leafwetness`, `Rain`, `Temperature`, `Relativehumidity` across Years 1–3 CSVs), 7 resistance inducers vs Untreated control.
5. **Corn Foliar Fungicides (`zenodo_5011313` / *PLOS ONE* 2019):** US & Ontario multi-state meta-analysis (`Effect Size Raw Data k=436`; `392` active trial arms with paired treated & non-treated ratings in `0–100%`).
6. **Soybean Leaf Rust (`zenodo_15081264` & `zenodo_4976364`):** Weekly severity (`1–5 WAI`, `0–100%`) and AUDPC across `36` genotypes (`zenodo_15081264`), plus `240` Williams 82 x DT2000 field RIL lines evaluated for season AUDPC in Vietnam (`mean=913.87`, `range 309.8–2113.0`) and Quincy FL severity (`zenodo_4976364`).
7. **Additional Corn Canopy Progression (`zenodo_8226344`, `CC0`):** Downloaded `859` temporal Corn NDVI and nitrogen-rate observations (`DAS_ConsTemporal_NDVI.csv`, `DAS_CoNS_temporal_leaf_samples.csv`) for abiotic/nutrient reference context (excluded from pathogen progression presets).

---

## 2. Supporting Open-Access Europe PMC Literature Indexed

Queried and archived across `data/manifests/dpsm_trials_and_oa_discovery.json` (`13` Open-Access PMC records) and `data/manifests/extra_oa_crops_dpsm.json` (`16` crop-targeted Europe PMC Open-Access articles with full-text XML downloaded under `data/raw/dpsm/oa_xml/`), alongside `data/raw/dpsm/zenodo_5521310/` (`WP3 Blatnik et al 2022_Plants 11_1319.xlsx`, *Rpi-Smira2/R8* potato late blight resistance isolates):

- **PMC9654290** (`10.3390/plants11212821`, *Plants* 2022): Yucatan plant extracts against Tomato *Corynespora cassiicola* / *Alternaria* AUDPC & biocontrol.
- **PMC10808435** (`10.3389/fmicb.2023.1304205`, *Front. Microbiol.* 2023): Comprehensive Asian Soybean Rust (*Phakopsora pachyrhizi*) epidemic drivers & interventions.
- **PMC7723277** (`10.1371/journal.pone.0241151`, *PLOS ONE* 2020): Silicon fertigation trials reducing Strawberry Powdery Mildew (*Podosphaera aphanis*) severity in UK commercial field trials (2014–2015).
- **PMC5889011** (`10.1093/jxb/ery021`, *J. Exp. Bot.* 2018): Potato late blight field resistance conferred by *R8*.
- **PMC6625158** (`10.3389/fpls.2019.00883`, *Front. Plant Sci.* 2019): Field RCBD evaluation of Groundnut early/late leaf spot disease progression at Tifton, GA (`oa_xml/PMC6625158.xml`).
- **PMC5698050** (`10.1111/pbi.12733`, *Plant Biotechnol. J.* 2017): Citrus canker lesion progression (`9 dpi`, lesion area in mm^2, `oa_xml/PMC5698050.xml`).
- **PMC8042644** (`10.1093/femsre/fuz024`, *FEMS Microbiol. Rev.* 2020): *Xanthomonas* epiphytic fitness & bacterial blight foliar severity suppression via SAR/biocontrol in field trials (`oa_xml/PMC8042644.xml`).
- **PMC7734056** (`10.3389/fcimb.2020.604923`, *Front. Cell. Infect. Microbiol.* 2020) & **PMC8951280** (`10.3390/microorganisms10030596`, *Microorganisms* 2022): Fungal/bacterial biocontrol impact on initial inoculum & apparent infection rate (`oa_xml/PMC7734056.xml`, `oa_xml/PMC8951280.xml`).

---

## 3. Crops Still Lacking Downloaded Time-Series / Treatment Trial Tables

For `chilli`, `cotton`, `groundnut`, `orange`, `peach`, `rice`, `strawberry`, and `tomato`, no open-access raw plot-level repeated-measure CSV/TXT trial archive with compatible CC-BY/CC0 terms was integrated into `dpsm_progression_studies.csv`. Scenarios for those crops in the Streamlit simulator rely on user-selected rates with explicit uncalibrated warnings.

