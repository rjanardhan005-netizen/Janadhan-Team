# Severity supervision audit

The preserved image splits contain 94,072 images. All 1,636 nonempty grades agree with the severity annotation table by ID, source, split, crop, disease and grade. All 1,636 processed images matched their manifest SHA-256. No ID, duplicate-group ID, original SHA-256, processed SHA-256 or identical dHash appeared across splits. This check cannot exclude related plants, adjacent views or near duplicates with different hashes.

| Split | Graded diseased | Ungraded diseased | Ungraded healthy | Mild | Moderate | Severe | Critical |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 1,143 | 51,013 | 16,047 | 566 | 297 | 185 | 95 |
| Validation | 244 | 9,568 | 3,117 | 120 | 63 | 39 | 22 |
| Test | 249 | 9,578 | 3,113 | 124 | 64 | 39 | 22 |

Healthy is a disease label. The severity field is empty on those rows. Any use of healthy controls as stage zero must be disclosed separately. The archived 3,362 denominator equals 3,113 healthy controls plus 249 graded cases. Only 249 of 9,827 diseased test images have grades. The 26 audit images match existing test images by processed SHA-256, so they are a diagnostic subset. Only cotton bacterial blight has a nonempty audit grade (critical).

## Source compatibility

- Mendeley 10.17632/489spnkhp5.1 supplies 1,445 graded rice sheath blight images. The source readme describes vertical lesion progression, chromatic intensity and density. Ingest merged source stages 2 and 3 into mild and mapped 4, 5 and 6 to moderate, severe and critical. Its stage 1 description “Healthy (Mild symptoms)” is ambiguous. Those 109/24/24 rows in train/validation/test were assigned healthy disease and left ungraded. Exclude them from unambiguous controls.
- Mendeley 10.17632/74jsdxtmx2.3 supplies cotton bacterial blight (119), fusarium wilt (47) and leaf curl virus (25). Raw folders contain mild, moderate and critical only. No severe cotton examples exist in these splits. All severe grades come from rice.
- The Baxade tomato repository contains 2,404 images in five percentage bins. Original hashes identify 1,537 late blight and 384 healthy images already in the classifier corpus, including 278 validation and 278 test examples. Four hashes occur in conflicting bins. The remaining 483 lack exact matches and cannot be assumed independent. The README does not establish independent expert grading. Quarantine until provenance, duplicate groups and bin semantics are resolved.
- DiaMOS Plant (Zenodo 5557313) is listed in local discovery metadata with a pear archive. No Pear.zip or DiaMOS-named payload was found under the data tree. Pear is outside the 13 supported crops.
- The Zenodo 22059910 potato archive contains 1,561 JPEGs. Its README explicitly excludes image-level classes, boxes and split assignments. Corteva potato late-blight observations are plot-level time series without matched leaf photographs.
- CitrusUAT (Zenodo 8294078) provides 953 leaf masks and corresponding regions of interest. Its source metadata describes threshold-based foreground extraction. No paired, independently annotated lesion masks were identified in the inspected image folders or staged archive paths. File-name searches cannot rule out undocumented embedded annotations.

Run dataset_audit.py from the PhytoSim-AI root with the original sibling data directory mounted read-only to regenerate dataset_audit.json. The application does not need this data directory to run.
