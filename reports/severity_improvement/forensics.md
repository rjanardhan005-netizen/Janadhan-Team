# Original severity benchmark forensic audit

## Why 97.35% and 10 of 13 stage-zero predictions coexist

Only 249 of 9,827 diseased test rows had source grades. Of the 3,362 rows scored for severity, 3,113 were healthy by disease label. Always predicting zero would score 92.59%. The model scored 3,103 of 3,113 healthy rows correctly but only 170 of 249 graded diseased rows. The much larger ungraded diseased cohort received 8,586 zero predictions out of 9,578 (89.64%). Without true grades that is a prediction frequency, not exact severity accuracy.

The 26 demonstration files all match test images by SHA-256. These previously reviewed examples cannot serve as independent validation or a pristine new test. Only the cotton bacterial blight example had a positive source grade (critical, correctly predicted 4). The other 12 diseased examples had no grade. Ten of those 12 received zero. Do not infer precise reference stages from disease presence.

## Label construction and training

| Split | Healthy | Mild | Moderate | Severe | Critical | Diseased without grades |
|---|---:|---:|---:|---:|---:|---:|
| Train | 16,047 | 566 | 297 | 185 | 95 | 51,013 |
| Validation | 3,117 | 120 | 63 | 39 | 22 | 9,568 |
| Test | 3,113 | 124 | 64 | 39 | 22 | 9,578 |

Original research source paths in this section are relative to the source archive. In src/phytosim_v2/metrics_and_tracks.py, map_v3_severity_to_5stage returns 0 for a healthy class and None for ungraded diseased rows. In scripts/train_v2/train_cvddm_v2.py, VisionV3Dataset returns -100 for None, and train, evaluation loss and metrics mask negative targets. No unrecognized nonblank grades were found. There is an upstream ambiguity. In scripts/data/ingest_rice_severity_v3.py, Stage-1 described as healthy with mild symptoms becomes healthy and hence zero (109/24/24 rows). Stages 2 and 3 collapse to mild, and 4–6 become moderate through critical based on spread up the plant. Cotton grades come from folder names in scripts/data/prepare_images.py. No severe cotton examples exist. Leaf lesion fractions and rice plant-height grades are different endpoints.

Train supervision is 93.35% healthy among valid severity targets. The four positive crop/disease pairs are rice sheath blight and cotton bacterial blight, fusarium wilt and leaf curl virus. Rice supplies 1,012 of 1,143 positive training grades. A head can learn source or crop cues without learning a transferable severity scale. This risk and the heavily asymmetric supervision are consistent with the failure pattern. They do not prove a single causal mechanism.

Training uses random crops/flips, affine changes, color jitter and noise. Cropping can change the visible fraction of disease. Evaluation uses RGB, direct 224 × 224 resize and ImageNet normalization. Focal classification uses train-only class weighting. The severity term uses unweighted cumulative BCE plus 0.25 times smooth L1 on expected stage, with severity weight 1.0. The selected checkpoint minimizes combined validation loss, not diseased-only macro-F1. models/cvddm/config.json records zero-based epoch 6 and best loss 0.0498578746.

## Decoder verification and full replay

The local model, losses and transform files hash-match their research source copies. The four outputs are a top logit and three raw increments. Subtract cumulative softplus increments plus 0.0001 per step from the top logit, apply sigmoid and difference adjacent survival probabilities with endpoints 1 and 0. Both evaluator and application choose the maximum of these five probabilities. No correction to the decoder is indicated. An independent float64 reconstruction differed by at most 1.85e-7 in probability with zero changed stages across all 12,940 cases.

The original checkpoint ran on the laptop using CUDA BF16 autocast, TF32 permitted, batch 64. All test processed image SHA-256 values matched the manifest. All three CSV hashes matched the preserved snapshot. The archived evaluation hash is recorded in forensics.json. The replay reproduced 3,273 exact and 3,350 within-one predictions, and the archived QWK. Expected-stage MAE changed by +0.00001316. Classification was 12,228/12,940 (94.4977%) versus archived 12,231/12,940 (94.5209%). This difference predates changing the severity head. The cause is unresolved. Compare candidate and original on identical frozen features separately from this historical difference.

| Original cohort | n | Exact | Macro-F1 | Expected-stage MAE | Hard MAE | QWK |
|---|---:|---:|---:|---:|---:|---:|
| All valid | 3,362 | 97.35% | .7187 | .0353 | .0309 | .9238 |
| Graded diseased | 249 | 68.27% | .6585 | .4027 | .3695 | .7457 |
| Rice graded | 217 | 73.73% | .6702 | .3086 | .2673 | .8365 |
| Cotton graded | 32 | 31.25% | .4222 | 1.0413 | 1.0625 | .5000 |

Macro-F1 averages stages with positive true support in each cohort. Stage-zero predictions on diseased rows still count as errors. QWK retains the five-point scale. Full matrix below uses truth rows and prediction columns. Remove the healthy row for the graded-only matrix. Crop-specific matrices and recall appear in forensics_benchmark.json.

| True stage | 0 | 1 | 2 | 3 | 4 | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3103 | 8 | 2 | 0 | 0 | 99.68% |
| 1 | 16 | 97 | 11 | 0 | 0 | 78.23% |
| 2 | 4 | 15 | 41 | 2 | 2 | 64.06% |
| 3 | 0 | 0 | 17 | 22 | 0 | 56.41% |
| 4 | 1 | 1 | 2 | 8 | 10 | 45.45% |

## Leakage checks and replay files

No shared IDs, duplicate groups, raw SHA-256, processed SHA-256 or exact dHashes across splits. The nearest same-crop cross-split graded dHash distance was eight bits. Neither check excludes repeated plants, acquisition-session correlations, transformed duplicates or shared site effects. Both graded sources appear in all splits. This is an in-source replay.

Run forensics.py and forensics_near.py with the original manifest directory as their sole argument. Run forensics_hashes.py with the original test CSV. After scripts/severity_improvement/extract.py has created the test cache, run forensics_score.py with the same CSV. All reports are written beside these scripts. These forensic scripts never update model weights.
