# Dual-laptop readiness

The controller owns AKM pretraining and SFT. DINO owns CVDDM, severity and measured-modality experiments. Both use local files, local environments and epoch-boundary checkpoints. Release instructions and the six Windows launchers are in scripts/train/worker/. No full model training was launched as part of deployment.

## Measurements on the RTX 4050

| Bounded real-data probe | Best measured setting | Rate | Sampled whole-board peak |
|---|---|---:|---:|
| AKM pretraining, validated text | 2,048-token microbatch budget, accumulation 2 | 20,659 target tokens/s | 1,726 MiB |
| Vision, serial decode | 8 images, accumulation 2 | 46.60 images/s | 670 MiB |
| Vision, two decode threads, TF32 enabled and fused AdamW | 8 images, accumulation 2 | 104.06 images/s | 670 MiB |

The two vision runs used the same locally validated subset. The candidate changed three settings together and followed a warmed filesystem. Its measured gain cannot be attributed to a single setting. Sequential and threaded decoding are checked for identical tensors. Defaults remain conservative. Full-epoch convergence equivalence and steady-state thermal performance still require validation. Wheel and CUDA native operator checks passed on the controller. At the measured AKM rate, 53.26M training tokens would take about 43 minutes per pass if the throughput held. Allow additional time for validation, checkpoint writes, tokenization and thermal variation.

Evidence is stored in runs/akm-prefreeze1/pretrain.probe.json, runs/vision-4050-probe.json and runs/vision-4050-candidate.json. No 3050 measurement is available from this execution session. The 95 W rating is user supplied. Retain the requested allocation pending DINO's actual probe.

## Transfer and snapshot checks

The bounded release contains 661 processed images, 446 train, 106 validation and 109 test, across 108 composite training classes. Sampling preserves real split assignments and includes graded examples. Source CSV hashes were stable across the copy. Each JPEG matched its producer processed SHA-256; the staged split passed the trainer's content and group checks. The package includes portable relative paths, taxonomy, snapshot audit and per-file SHA-256 inventory. Raw downloads, AKM corpora, credentials, installed environments and old checkpoints are excluded.

A local Robocopy and destination rehash succeeded. The remote host accepts TCP 445. In the Codex execution context the SMB file read and Robocopy failed with Windows 1326. Use deploy_worker.ps1 in the authenticated PowerShell session. A successful UNC deployment starts a background result collector in that session. DINO installs its local CUDA-enabled environment and benchmarks when its launcher is executed manually. The full-training launcher requires a separately packaged final validated snapshot.

## Research commands

From the project root, substitute actual checkpoint and immutable manifest paths:

    .\.venv\Scripts\python scripts/train/vision_research.py --checkpoint BEST.pt --manifest VISION.jsonl --taxonomy TAXONOMY.json --output runs/vision-evaluation
    .\.venv\Scripts\python scripts/train/research_metrics.py curves --metrics metrics.jsonl --output runs/training-curves.png
    .\.venv\Scripts\python scripts/train/research_metrics.py facts --checkpoint SFT.pt --questions reviewed-qa.jsonl --output runs/factual.json
    .\.venv\Scripts\python scripts/train/study_evaluation.py --records data/raw/dpsm/zenodo_6352735/corteva-potato-late-blight.txt --output runs/study-evaluation

Reviewed QA rows require id, question, source and a list of accepted short answers. Optional evidences contain doc_id and evidence_text. The score is normalized short-answer exact match. Free-form agronomic correctness needs separate human grading. For vision ablations use separate config copies and work directories, hold seed and split constant, and select on validation. Config options include balance (weighted or sampler), image_only, decode_threads, fused_adamw, tf32 and lr_schedule (cosine). The within-checkpoint CNN and fused comparisons complement separately trained image-only baselines.

DPSM's descriptive experiment yielded held-site-season severity-fraction MAE/RMSE of 0.1975/0.2805 for untreated plots and 0.0830/0.1360 for treated plots. This interpolates observations within recorded follow-up and pools equally by site-season. Bands bootstrap whole groups. These are retrospective trajectory reconstruction errors. Treatment arms may differ in timing, case mix and management. Out-of-study treatment efficacy, Markov transitions and prospective progression forecasts remain unvalidated. Results and the observed trajectory plot are in runs/study-evaluation/.

## Final verification

The real SFT probe selected 2,048 tokens with accumulation 2, measured 13,106 supervised tokens/s and sampled 1,675 MiB total board use. In a synthetic one-step comparison using identical data, weights and stochastic seed, baseline and optional optimizer/TF32 settings both produced loss 4.7578125 and maximum absolute parameter difference 1.1921e-7. See runs/vision-numerical-parity.json. These checks do not establish equal convergence.

Use release PhytoSim-Bench-02. Its local transfer contained 695 files including SHA256.json. The inventory and each of its 694 payload hashes matched at the destination. The benchmark release rejected a full-training attempt before starting optimization. The default controller PowerShell successfully ran deployment; the separate Windows PowerShell 5 invocation here encountered AuthorizationManager. Use an authorized PowerShell installation and the existing organizational execution policy.
