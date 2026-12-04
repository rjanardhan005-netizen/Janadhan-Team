# Severity head experiment

Run from PhytoSim-AI using the existing GPU environment. The four scripts live in scripts/severity_improvement. No network, training of vision features, or external machine is required. Source images and manifests are read in place from the existing parent Project data tree. Supply a different root containing data/manifests and data/processed as the first positional argument to extract.py and precision.py and as --data-root to train.py fit if needed. Cached features and all outputs stay in reports/severity_improvement. The packaged sidecar needs no training data at inference.

    .venv_gpu/Scripts/python.exe -B scripts/severity_improvement/extract.py
    .venv_gpu/Scripts/python.exe -B scripts/severity_improvement/train.py fit
    .venv_gpu/Scripts/python.exe -B scripts/severity_improvement/train.py evaluate
    .venv_gpu/Scripts/python.exe -B scripts/severity_improvement/verify.py
    .venv_gpu/Scripts/python.exe -B scripts/severity_improvement/precision.py

These commands regenerate research artifacts. They never replace models/cvddm/best.pt or the packaged experimental model. The latter is a verified byte copy of training_selected.pt from this run. The app checks the SHA-256 of the base checkpoint, sidecar and ordered class map before inference. Model files are local and excluded by the repository's weight ignore rules.

## Study design

The original model ran in evaluation mode with all parameters frozen. The extractor used PIL RGB, the existing deterministic 224-pixel evaluation transform, CUDA BF16 autocast with TF32 enabled and batches of 64. It computed train, validation and test features before fitting. Only the train and validation caches were loaded for selection. The test cache was scored with the selected head after locking the winner and SHA-256 in training_validation.json. This is the archived test split, previously evaluated by the original research project, so it is not a fresh external cohort.

Training used 1,143 source-graded images plus 1,436 explicit healthy rice and cotton controls. It excluded 109 ambiguous rice Stage-1 controls and all ungraded disease rows. Historical evaluation retained the original healthy mapping for comparability. Graded-only evaluation avoids those healthy controls. The only trainable parameters were the 512-to-4 linear CORAL head initialized from the base checkpoint. Seed 417, batch 128, AdamW 0.0005, weight decay 0.01 and gradient clipping 1.0 were fixed. The loss combined cumulative BCE and 0.25 times smooth-L1 on expected stage. Uniform shuffling, square-root inverse frequency weighting, and inverse frequency sampling with replacement were evaluated at epochs 1, 3, 5, 10, 20 and 40.

The initial ungated candidates lost one or two correct healthy validation calls. We then compared minimum classifier confidence 0, 0.8 and 0.95 on validation only. Selection maximized macro-F1 over supported graded stages with healthy recall no lower than baseline. Ties favored higher exact accuracy then lower hard MAE. The winner used balanced sampling, epoch 10 and confidence 0.8. It only acts for predicted rice sheath blight, cotton bacterial blight, cotton fusarium wilt or cotton leaf curl virus. Other images retain the original research prediction for comparison. An unchanged output does not imply reliability. The candidate never forces a minimum stage.

## Results and limitations

The validation graded subset improved from 179/244 to 184/244 exact and 0.7473 to 0.7695 macro-F1. On the 249 graded test images the corresponding changes were 170 to 175 exact and 0.6585 to 0.6978 macro-F1. Expected-stage MAE fell from 0.4027 to 0.3793 and QWK rose from 0.7457 to 0.7670. Moderate recall fell from 41/64 to 36/64. Stage-zero errors remained at 21. Rice accounted for all net gain (160 to 165 of 217). Cotton stayed at 10/32. There are no severe cotton training examples. Of 202 routed graded examples, 11 errors became correct and 6 correct calls became errors. The two-sided exact McNemar p-value is 0.3323 under paired independence assumptions, computed as twice the binomial probability of at most 6 successes in 17 fair trials. The observed gain is inconclusive. No broad crop generalization or clinical calibration is established.

The BF16 disease replay was 12,228/12,940 (94.4977%) versus archived 12,231/12,940 (94.5209%). The three-image net difference predates the sidecar. The implementation returned exactly unchanged disease logits on every image. The original ordinal decoder reproduced archived exact accuracy and QWK. Small changes to expected-value MAE remain. See training_precision.json for the separate FP32 precision check, training_parity.json for the single-image helper check and training_test.json for full confusion matrices. The macro-F1 convention averages stages with true support and still counts false zero predictions as misses.
 
The secondary CUDA FP32 replay at batch 32 (cuDNN TF32 enabled, matrix multiply TF32 disabled) changed 15 class predictions versus BF16 and yielded 94.4822% disease accuracy with identical logits before and after the sidecar. Graded accuracy rose from 171 to 176 of 249 and macro-F1 from 0.6609 to 0.7028. This demonstrates numerical sensitivity but does not establish why the archived results differ.
