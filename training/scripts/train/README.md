# Training and integration

From the repository root, run these once each relevant export is final. Keep one work directory per immutable dataset version. Run the stages serially on this GPU. The pipeline writes to the chosen directory and can be invoked again after interruption. A partially completed epoch is replayed. For individual stages, custom manifests, CPU selection or validation-only evaluation use run.py --help.

```powershell
.\.venv\Scripts\python scripts/train/pipeline.py vision --work runs/v1
.\.venv\Scripts\python scripts/train/pipeline.py pretrain --work runs/v1
.\.venv\Scripts\python scripts/train/pipeline.py sft --work runs/v1
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python scripts/train/benchmark.py --steps 60 --output scripts/train/benchmark.synthetic.json
```

## Manifest interface

The three pipeline commands above now stop after validation and a bounded CUDA probe. The one-shot first_probe.py waits for stable producer files and runs the first eligible probe. It writes a completion pointer under runs/first-probe and per-snapshot diagnostics to preflight.log. Failed validation holds that export version. On this laptop, the probe samples whole-device usage via nvidia-smi every 100 ms and chooses the fastest measured candidate leaving at least 768 MiB. Board memory includes other applications. A short sample can miss transient peaks.

For full training after validation, append --train to the corresponding pipeline command. Reissue the identical command and work directory to recover automatically from last.pt (or best.pt when the first last.pt was interrupted). For example:

```powershell
.\.venv\Scripts\python scripts/train/pipeline.py vision --work runs/v1 --train
.\.venv\Scripts\python scripts/train/pipeline.py pretrain --work runs/v1 --train
.\.venv\Scripts\python scripts/train/pipeline.py sft --work runs/v1 --train
```

Real training validates every split, binds the processed image contents or text manifest to the checkpoint and verifies tokenizer provenance. SFT also checks the pretraining manifest. Text overlap checks use normalized documents, prompts and sampled 48-word passages; paraphrases and arbitrarily shifted overlaps can escape detection. Vision checks source hashes, decoded pixels, supplied perceptual hashes, group assignments and folder labels. A clean check cannot establish biological label accuracy. Upstream mappings of generic citrus or bell pepper require dataset-owner review before those rows train under orange or chilli. The row field label_mapping_reviewed=true records that decision.

adapt.py reads the split files specified by Antigravity in HANDOFF.md. Vision paths are absolute or project-relative. Specify --image-field for a custom CSV header. Specify --group-field for a verified source grouping field. The defaults are group/dup_group_id for images and group/document_id/url for text. For a reviewed one-document-per-row corpus, --group-field id is appropriate only after upstream cross-split deduplication. The adapter checks all 13 named crops in train and rejects held-out classes absent from train. The adapter accepts a reviewed severity CSV with id or image_id, severity, severity_kind and severity_source. Supply it with --severity-csv if annotations are separate.

Alternatively pass a UTF-8 combined JSONL directly to run.py. Every row needs unique string id, split (train/val/test) and group. Keep related plants, acquisition sessions or source documents in one split. Vision rows need image (relative to manifest or absolute), crop and disease. Taxonomy JSON maps each of 13 crop names to a list of disease strings; crop/disease tuples in sorted order are stored in the checkpoint. Pretraining rows need text. SFT rows need prompt and response. The tokenizer uses only pretraining train rows. Upstream must also prevent corpus overlap between pretraining and SFT evaluation.

Optional severity is a genuine reviewed annotation. Default grade mode accepts mild, moderate, severe or critical with severity_kind=source_grade. Fraction mode accepts a numeric fraction of affected tissue with severity_kind=human_fraction or measured_fraction. Choose one mode per run in config. Both require severity_source naming the original record. Missing targets are omitted from the loss. The app only returns severity for predicted classes with training annotations. Annotation provenance must be verified by the dataset owner.

Optional env keys in fixed order are temperature_c, humidity_pct, rainfall_mm_24h, soil_moisture_vwc_pct, ph, n_mg_kg, p_mg_kg, k_mg_kg. Omit absent measurements or use JSON null. CSV exports may carry these as nullable numeric columns. Pair measurements with images upstream. Train-only means and scales, a presence mask and an image-only fallback handle missingness. Features absent throughout training are ignored at inference.

## Models and outputs

CVDDM trains EfficientNet-B0 from random initialization with crop/disease and severity heads. MCCE adds a residual classifier using 1,280 image features, eight standardized measurements and eight mask bits. Both classifiers receive supervised loss. AKM uses 12 pre-norm causal blocks, width 576, nine heads, tied embeddings, 256 positions and an 8,192-slot vocabulary. Byte-level BPE covers unseen bytes. SFT masks prompt targets and right padding. Long documents use consecutive context windows. Training uses SDPA, CUDA autocast, block recomputation, length-bucketed text batches and four accumulated microbatches.

best.pt minimizes validation objective. last.pt retains model, AdamW, scaler, RNG, history, input fingerprints, normalization and label metadata. metrics.jsonl records each completed epoch and elapsed-time projection. eval-test.json contains held-out results for the best weights. Real ETA reflects train and validation iteration after the first complete epoch; allow extra time for checkpoint writes. Benchmark JSON measures warmed, in-memory synthetic training; real decoding, I/O, padding and sustained thermals affect throughput.

For app integration put src on the Python path. Load phytosim.inference.Predictor(best_path) once. Call diagnose(PIL_image, env_dict) for vision or complete(prompt, max_tokens=64) for AKM. Use phytosim.simulation.simulate for DPSM. Its day-zero through day-N outputs are 5th, median and 95th percentile scenario trajectories. Initial burden, daily change, hypothetical daily symptom relief and variability are caller-supplied assumptions. A categorical severity grade cannot initialize a fractional burden without independent calibration. Simulation outputs have no empirical treatment efficacy or forecast calibration.
