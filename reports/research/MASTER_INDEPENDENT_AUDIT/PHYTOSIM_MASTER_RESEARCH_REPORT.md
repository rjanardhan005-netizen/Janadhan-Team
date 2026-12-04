# PhytoSim AI | Independent research audit

1 December 2026 • Evidence cutoff at repaired AKM step 3169

## Contents

1. Executive summary
2. Research objectives
3. Complete project history
4. Repository and artifact inventory
5. Research paper requirements
6. Dataset acquisition and engineering
7. Dataset quality and leakage analysis
8. Complete system architecture
9. CVDDM architecture and results
10. MCCE architecture and validation
11. AKM architecture and training
12. Failed AKM forensic investigation
13. Repaired AKM stability evaluation
14. Conversational intelligence
15. RAG architecture and evaluation
16. DPSM architecture and validation
17. Application architecture
18. Baseline comparisons
19. Experimental results
20. Hardware and computational performance
21. Paper compliance matrix
22. Failure modes and risk assessment
23. Research limitations
24. Remaining implementation requirements
25. Deadline completion strategy
26. Future research directions
27. Final scientific conclusion
28. References
29. Technical appendices

## 1. Executive summary

PhytoSim supports a research demonstration of multicrop image classification, source retrieval and retrospective disease simulation. The strongest result is 94.52% held-out accuracy and 85.80% macro-F1 across 108 crop–disease labels. On 8,617 examples in the 39-label slice the same model reaches 95.58% accuracy. Neither evaluation reproduces the manuscript cohort. The language model improves on a bounded validation set but its recorded free response still fails a basic crop-disease question.

The fitted progression model loses to persistence on both empirically evaluated arms. The environmental cause classifier has no paired numeric observations in the frozen vision manifests. These findings constrain the scientific claims appropriate for the December 2 demonstration. Evidence [1–6].

## 2. Research objectives

The paper combines disease and ordinal severity recognition, environmental attribution, an agricultural language model and intervention simulation. This review asks separately whether the code implements each objective, whether an experiment measured it and whether the comparison supports the proposed scientific claim. Unit tests and example screens establish different things from held-out field observations.



## 3. Complete project history

The manuscript family specifies the original target. The prototype implemented B0 vision and a 52.7M decoder; freeze01 contains pretraining, instruction tuning and held-out evaluations. The later paper track introduced hybrid B3 vision, a 6+6 encoder–decoder, a seven-category context model and a five-state progression model. DINO supplied the synchronized classification run. The initial encoder–decoder degraded during pretraining and an independently named repair run restarted from fresh initialization. These are artifact-linked milestones; file timestamps cannot establish authorship or every historical action.

See paper-sources.json for version hashes, COMPLETE_PROJECT_INVENTORY.csv for UTC modification times, and the respective events.jsonl files in the failed and repaired run directories. Collector locks alone cannot establish that a remote experiment completed.

## 4. Repository and artifact inventory

The inventory records project files and logical byte sizes, including source, environment libraries, raw inputs, packaged copies, tokenizer caches, run logs and synchronized outputs. The companion collection index separates physical collections from discovery candidates. Summing duplicated package trees overstates unique disk allocation. Source imports or producer references require inspection for exact dependency edges; the catalog provides coarse associations.

No project-root Git revision was available. Checkpoint ZIP directories were inspected without opening pickled objects. Archive structure alone cannot certify optimizer-state restoration, tensor finiteness or authenticity. The reproducibility manifest lists the inspected archives and evidence digests.



## 5. Research paper requirements

The original Downloads manuscript and later Desktop working edition agree on 84,376 images, 13 species, 39 disease/healthy classes and a 59,063/12,656/12,657 split. The working edition specifies 224-pixel input, a nominal batch of 32, AdamW, a 100-epoch upper bound and five severity levels. It reports eight baseline triples of accuracy, macro-F1 and latency plus four intervention comparisons. Source locators and edition differences remain visible in manuscript-extracts.csv.

The ≈50M, 768-wide, 12-head, 12-layer encoder–decoder requirements are incompatible for the implemented dense feed-forward and attention design. Separate the design budget from the architecture specification before using either as a compliance criterion.

## 6. Dataset acquisition and engineering

The combined manifest has 94,072 rows, 108 composite labels and 13 crops. Train/validation/test counts are 68,203/12,929/12,940. Counts range from 4 to 5,550 per composite class. The source registry records upstream identifiers and declared licenses. Several collections are candidate metadata, not training inputs. Licenses in the registry are declarations and can require per-source review before redistribution.

Text v3 train contains 693,840 documents across eleven shards. UTF-8 text fields occupy 4,681,542,446 bytes; serialized JSONL adds identifiers and metadata. The token cache contains 1,072,666,384 raw BPE tokens. Reconstructing packing from document lengths gives 537,181,086 continuation labels per nominal epoch. Prefix tokens condition the encoder; BOS/EOS boundaries, short tails and packing change the ratio slightly. See audit_analysis.py and [3].



## 7. Dataset quality and leakage analysis

All 94,072 processed hash values are distinct and none of 77,632 supplied duplicate groups crosses a split. This checks manifest identity and the supplied grouping; pixel-level near-duplicates, photographer/site leakage, source errors and mislabeled images require additional evidence. Only 1,143/244/249 nonempty severity grades occur in train/validation/test. Every one of the eight numeric environmental columns is empty across all three splits.

Whole-document normalized identity checks found zero duplicated training documents and zero exact train–held-out document matches. A direct phrase search located 92 training documents mentioning the toy character Mr. Potato Head. A mention alone cannot label a complete document. Six seeded excerpts per shard yielded a document-weighted estimate of 4.2% explicitly about plant disease/pathology, 68.3% broadly related, 25.9% peripheral/unclear and 1.6% off-domain. Broad includes farm policy, markets and industry news. These are single-reviewer excerpt judgments with substantial sampling uncertainty. Embedded evaluation passages and near paraphrases remain untested.

In 31,522 SFT training examples, 2,925 contain more than two messages; neither held-out split contains such an example. There are 29,348 distinct normalized training answers and 11,244 boxed targets (35.7%). No training user turn exactly matches a held-out SFT prompt or registered RAG test query after normalization. Reused documents, repeated follow-up templates and semantic leakage remain possible. One sample correctly computes 1,090/155 ≈ 7.03; another moves from a vague symptom to product-specific advice without diagnostic evidence. Arithmetic correctness does not establish clinical or agronomic validity.

The retrieval corpus has 2,925 records. Of 65 unique expected evidence IDs in registered test questions, 4 have evidence text that exactly matches a normalized SFT training answer. In total 93 training answers match a complete evidence record. This tests answer/evidence reuse, which an exact question-string comparison misses. It does not establish that the evaluation prompts themselves were trained on.

![Figure 1. Image rows by crop across the three frozen splits.](figures/crops.png)

## 8. Complete system architecture

Vision extracts spatial and pooled features from RGB images. MCCE combines visual priors with observed context and passes a context representation downstream. Retrieval finds evidence and either supports a generated answer, returns retrieved material or rejects the question. DPSM advances a state distribution under a chosen scenario. In the application these capabilities also have separate entry points; the conceptual flow in Figure 2 does not prove a jointly trained end-to-end system.

## 9. CVDDM architecture and results

The first implementation uses EfficientNet-B0 with a classification head and masked severity supervision (four-grade classification or fractional regression). PaperCVDDM uses a B3 backbone with an ImageNet initialization path, projects its 1,536-channel map to 512, prepends CLS to 49 spatial tokens and applies six eight-head pre-norm blocks. The fused pooled CNN, CLS and mean spatial features feed classification and ordinal heads. The five stages use four cumulative thresholds. Focal gamma is 2.0 and the ordinal objective includes an MAE term. Configuration specifies 224 pixels, microbatch 8 × accumulation 4, dropout 0.30, cosine learning rate and patience 10. BatchNorm statistics still see the microbatch. [1]

The epoch-16 record gives 31,794,840 trainable parameters, train loss 0.01309 and validation loss 0.08289. Validation accuracy is 94.68% globally and 96.05% on the 39-class slice. Held-out 108-class precision/recall/macro-F1 are 85.01/88.81/85.80%; the 39-class values are 96.82/94.28/95.45%. Predictions use argmax over all 108 logits before selecting examples by true label. Out-of-slice predictions remain errors. Macro averages include classes with test support. [2]

Ordinal exact accuracy is 97.35%, within-one accuracy 99.64%, expected-stage MAE 0.0353 and quadratic weighted κ 0.9238 on 3,362 eligible examples. Only 249 test manifest records carry explicit grades. Healthy-category stage zero supplies most labels under the evaluator. A grade-only confusion matrix and disease-only MAE are needed before claiming severity generalization. Training accuracy, weighted F1, calibrated probabilities and classwise predictions are absent from the synchronized test summary.

Training applies resized random cropping, horizontal/vertical flips, affine scaling/rotation, color jitter and Gaussian noise. Evaluation resizes deterministically. Both paths normalize with ImageNet channel statistics. See src/phytosim_v2/augmentations.py.

![Figure 2. Implemented components and selected data paths.](figures/system.png)

## 10. MCCE architecture and validation

The seven outputs represent fungal, bacterial, viral, nutrient, water, environmental and mixed hypotheses. A deterministic disease-to-cause mapping initializes the visual prior. Numeric inputs include temperature, humidity, rainfall, moisture, pH and N/P/K. Region and season add categorical terms. Missing flags suppress Gaussian likelihood contributions. Entropy summarizes the resulting distribution; it is not evidence of causal identification.

For observed feature set O, logits use log prior + w·Σ log p(xj|c)/max(1,|O|) + residual, followed by softmax. This averaging tempers evidence relative to an independent likelihood product. A missing numeric input needs a finite placeholder before arithmetic; multiplying NaN by zero does not mask it. No paired measurements or independent cause labels support predictive accuracy, calibration or superiority over image-only inference. [4]

## 11. AKM architecture and training

V1 is a tied decoder-only Transformer with 8,192 vocabulary entries, learned positions (256), width 576, 12 blocks and nine heads. Its parameter count is 8192×576 + 256×576 + 12×(12×576² + 13×576) + 2×576 = 52,732,800. Its causal next-token objective and SFT loss apply to different distributions from v2. Freeze01 records test losses 3.2334 (pretraining) and 0.5607 (SFT), with perplexities 25.37 and 1.75 respectively.

V2 has 16,384 vocabulary entries, width d=768, twelve 64-dimensional heads and six encoder plus six decoder blocks. P = Vd + 6(12d²+13d) + 6(16d²+19d) + 4d = 111,823,872. Tied embeddings avoid a duplicate output matrix. Eighteen attention modules × two 64-element Q/K gains add 2,304 in the repair. RoPE rotates self-attention queries and keys. Encoder padding masks, causal decoder self-attention and encoder cross-attention serve different purposes. The target continuation is disjoint from its prefix; decoder input is BOS followed by the continuation shifted by one. [3]

Packing can concatenate documents inside a span separated by EOS. The encoder can therefore see unrelated documents preceding the decoded continuation. Reported training tokens count labels consumed by the objective, not unique textual facts or effective domain examples.

V1 freeze configuration uses a 2,048-token budget, accumulation 2, LR 3×10⁻⁴ and early-stopping patience 2. Its FFN width is 2,304. In v2 the FFN width is 3,072, with up to 256 prefix and 256 continuation tokens in the packing workflow. The repaired path adds FP32 attention computation and Q/K normalization; checkpoint configuration and tokenizer identity must accompany the weights.



## 12. Failed AKM forensic investigation

The historical trace contains 70,927 consecutive steps. Loss reached 5.025 at step 1,954. The first raw gradient norms above 10, 100, 1,000 and one million occur at steps 2,216, 3,023, 5,003 and 12,111. The peak is 2.38e+12 at step 69,351. At step 70,927 the loss is 9.365 and the norm 6.01 billion. Uniform-logit cross-entropy is ln(16,384)=9.704. Collapse produced repetitive output, despite early loss falling well below this reference.

The completed epoch record shows train loss 8.0321 and validation loss 9.2690 (perplexity 10,603.69) after 537,137,821 labels, 43,265 fewer than the nominal cache total. Reported checkpoint inspection found decoder.0.cross_attn.q_proj.weight standard deviation 0.2384; this is a historical inspection, not a fresh tensor measurement. The trajectory supports numerical instability and ineffective optimization. Attention scaling, learning rate and residual initialization are plausible coupled causes. No controlled single-change experiment identifies a unique cause. [3]

The saved generation probe reports greedy distinct-1 of 0.0208, trigram repetition of 0.9783 and zero average agricultural-keyword hits. Sampling raised distinct-1 to 0.8527 but still yielded zero average agricultural hits. Diversity therefore did not rescue relevance. One-epoch validation and short preflight tests allowed thousands of unstable updates to pass before held-out quality was evaluated. Source: runs/akm-paper-v2/eval_ep1/inference_outputs.json:2–9.

![Figure 3. Failed AKM run. The raw gradient axis is logarithmic.](figures/failed.png)

## 13. Repaired AKM stability evaluation

The repair combines Q/K normalization, residual initialization changes, smaller peak LR, warmup, FP32 loss arithmetic and finite-gradient checks. Historical tiny-batch checks report FP32/BF16 losses 9.8454/9.8453; tiny overfit reaches 0.0189 at 100 updates. In the frozen audit window the active run reached step 3,169, 24,607,388 training labels and 0 skipped updates. Largest logged raw norm was 17.77. The displayed clipped norm is min(raw,limit), not an independent post-clip measurement.

Bounded validation improved from 7.0430 at 500 to 4.9871 at 3,000 (perplexity 146.51). At equal exposure, historical and repaired moving-average losses are 5.416 and 5.129. The original also improved early. The repair is learning the objective; sustained stability past historical failure thresholds and agricultural factuality require separate evidence. The diagnostic greedy answer at step 2,000 repeats generic prose. [3]

Static mask and encoder sensitivity checks, the 100-step overfit check and 500/1,000/2,000-step evaluation gates have records. The 5,000-step gate, 10,000-step gate and a full repaired epoch were beyond the audit cutoff. Bounded validation uses at most 120 batches. A finite loss or falling mean norm cannot exclude rare head-specific attention saturation.

![Figure 4. Repaired AKM optimizer telemetry within the audit cutoff.](figures/repair.png)

![Figure 5. Bounded validation loss at recorded evaluation gates.](figures/validation.png)

## 14. Conversational intelligence

Direct Track A generation gives an incorrect definition of photosynthesis and drifts to phosphorus on the follow-up. A later certainty question elicits an unrelated boxed calculation. The RAG wrapper rejects several of these turns, including an unsupported commodity-price request. The saved interaction distinguishes an appropriate refusal from a factual answer. A baseline of 100 SFT examples yields direct BLEU-4 0.249, ROUGE-L 0.460 and BERTScore F1 0.786. These overlap metrics coexist with basic factual errors.

The v2 instruction builder preserves the current question and constructs bounded evidence/history context; the app uses a separately truncated history string. No held-out multi-turn conversations exist in sft_v2 val/eval. Context retention, corrective feedback, uncertainty and citation entailment therefore need dialogue-level grading. A ChatGPT-like conversation is unsupported. [5]

A source-level budget error exists in scripts/train_v2/conversation_format.py: max(48, remaining//2) may exceed the remaining space. With ten free tokens and at least 48 evidence tokens, the function can return 38 tokens over budget. A final length assertion and a long-question test are missing from this path.

## 15. RAG architecture and evaluation

The local knowledge base contains source-tagged snippets, a BM25 index, BGE-small embeddings and a FAISS index. The wrapper exposes retrieved evidence, sources, a fallback when generation lacks grounding, and rejection for low relevance. In the recorded 65-positive benchmark Recall@1 is 0.1692 and Recall@3 is 0.6000; five unsupported controls were rejected. Crop/disease-label recall measures a weaker condition than retrieving the expected evidence. A five-example negative set leaves rejection reliability poorly constrained.

In the independent task represented by the saved 100-example NLG evaluation, RAG rejected 90, generated four grounded answers and used evidence fallback six times. RAG BLEU-4 was 0.0380 and BERTScore F1 0.4562. Disagreement with a training-style reference can reflect rejection or fallback. It cannot by itself measure citation correctness. See reports/RAG_KNOWLEDGE_REPORT.md:24, data/rag/eval_questions.jsonl and [5].

The packing helper defaults to 120 evidence words. The final gate scores shared answer/evidence vocabulary. A contradictory answer can reuse the same words; attached source IDs alone do not establish entailment. In the saved 11-turn chat probe the wrapper rejected nine turns and returned retrieved evidence twice. It returned zero accepted AKM-generated answers.

The machine-readable benchmark records class recall@1 of 0.9846 against exact-document recall@1 of 0.1692. Selecting the right disease family seldom guarantees selection of the expected evidence document. See data/rag/akm_rag_contract.json, eval_benchmark.



## 16. DPSM architecture and validation

The five-state Markov model constructs a scenario-conditioned transition matrix P and propagates π(t+Δ)=π(t)P^Δ. The expected fractional severity is π·stage_centres. Environmental modifiers and unobserved scenarios embed modelling assumptions. State dispersion is conditional on these assumptions; a prediction interval also needs uncertainty about fitted parameters and between-study variation.

Leave-one-site-season-out evaluation on potato late blight uses 11,582 untreated transitions across 15 site-seasons and 114,850 fungicide-arm transitions across 18. For untreated next-visit RMSE the persistence/prior/fitted values are 0.0459/0.0591/0.0623. For fungicide the values are 0.0200/0.0541/0.0535. Persistence wins both. Fitted exact-stage accuracy is 97.23% and 99.21%; discretization and many small changes make continuous RMSE essential. The evaluator clamps visit gaps to 1–30 days. The empirical endpoint baseline uses a different horizon. [6]

The retrospective trajectory analysis separately reports untreated MAE/RMSE about 0.197/0.281 and treated about 0.083/0.136. These reflect retrospective trajectory reconstruction. Nutrient, irrigation and integrated-management scenarios have example outputs but lack a corresponding held-out treatment-effect experiment. No field intervention recommendation follows from these results.

The study manifest lists potato 6352735 (127034), potato 5521310_potato_rpi_1to8dpi (1061), apple 6520484_leaf_intensity (315), apple 6520484_leaf_freq (1165), grape 15077508_downy_mildew (40), grape 15077508_powdery_mildew (40), corn 5011313_corn_fungicide (392), soybean 15081264_soybean_rust (36), soybean 4976364_soybean_rust_ril (240). Counts are registry observations; denominators include repeated visits, summaries and ordinal phenotypes. Splitting arbitrary rows as independent examples would inflate precision.

## 17. Application architecture

The Streamlit app has diagnosis, AKM chat, progression simulation and dataset exploration tabs. It discovers local checkpoints and displays model/source status. The chat keeps session state and uses up to four preceding messages truncated to 120 characters each, plus the active question. Source mode changes between direct generation, grounded generation, retrieval fallback and unsupported. A synchronous complete() call precedes rendering, so the stop control cannot establish cancellable token-by-token inference. [7]

The audit did not launch the app or deserialize checkpoints during active training. A working source route and available checkpoint are weaker evidence than a cold-start test of each tab on the exact demonstration machine.

Integration defect found by tracing the live code path: app/streamlit_app.py:140–145 always constructs phytosim.inference.Predictor. Its constructor requires signature and metadata and instantiates only v1 Vision or v1 AKM (src/phytosim/inference.py:13–37). Filename discovery nevertheless offers v2 AKM paths. The v2 training checkpoint contract uses config and model state. The displayed picker therefore does not establish a usable v2 chat or hybrid-vision loader. Demonstrate the synchronized v2 result offline or provide a separately tested matching adapter.



## 18. Baseline comparisons

The original table includes AlexNet, VGG16, ResNet-50, DenseNet-121, EfficientNet-B3, MobileNetV3, ViT-B/16 and Swin-Tiny. The declared Swin-Tiny values are 93.1% accuracy, 92.7 macro-F1 and 41.3 ms. A baseline registry and collector lock exist. A matched set of eight trained checkpoints, split hashes and latency measurements was unavailable. The 39-class slice from one 108-class classifier cannot serve as a separately trained paper reproduction.

The most defensible baseline comparison is the within-study DPSM comparison with persistence. Its result goes against the fitted model on both arms. No result can be classified as exceeding the original manuscript under established comparable conditions.

## 19. Experimental results

Table 1 summarizes the strongest directly traceable measurements. ALL_EXPERIMENTAL_RESULTS.csv retains numeric fields from test, validation, benchmark, feasibility-related and stability artifacts with their native keys and paths. Individual optimizer steps remain accessible in source JSONL and Figure 3. Distinguish a recorded score from an independent rerun on predictions.

The DINO progress snapshot extends into epoch 17 while the synchronized metrics file records completed epochs through 16 and also contains a test summary. The artifacts need a checkpoint digest and run event linking the test result to a precise epoch. Uncertainty across random seeds is unavailable.

![Figure 6. DINO validation accuracy by completed epoch.](figures/vision.png)

Table 1. Held-out evaluation.

| Evaluation | Cases | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| DINO • 108 labels | 12,940 | 94.52% | 85.80% |
| DINO • 39-label slice | 8,617 | 95.58% | 95.45% |
| Ordinal stage | 3,362 | 97.35% | — |

## 20. Hardware and computational performance

Primary hardware is the i7-14700HX/RTX 4050 laptop with 16 GB RAM. DINO is the i5-13450HX/RTX 3050 laptop with 16 GB. Worker detection records 6,144 MiB VRAM, driver 581.86 and about 127.2 GB free at collection. The advertised 95 W is a hardware specification. Across 2,135 DINO telemetry samples spanning 3.00 hours, observed maxima were 88 °C, 100% utilization, 4471 MiB VRAM and 100.3 W. The sample window does not establish wall time for every epoch or the cause of a clock change. Epoch 16 recorded 108.13 train images/s.

The repair averaged 8,708 target tokens/s at the cutoff. At the observed wall time per step the 5,000-step cap was about 27 minutes away. At the measured token rate the hypothetical remainder of two full epochs was 33.5 hours. These projections assume unchanged thermals, batching and evaluation overhead. The repair telemetry gives about 1280 MiB per optimizer checkpoint. Training throughput does not establish inference latency.

A separate DINO benchmark on the earlier vision implementation selected batch 8 × accumulation 2, recorded 112.31 images/s and sampled peak board memory of 1,530 MiB. That value cannot predict the B3 hybrid training footprint. The failed-run benchmark used the RTX 4050 and CUDA BF16, while the stable run uses a changed attention path.

![Figure 7. Recorded GPU utilization and temperature on DINO.](figures/worker.png)

## 21. Paper compliance matrix

PAPER_CLAIM_VERIFICATION.csv records edition, locator, paper wording, implementation, evidence, discrepancy, status and corrective action. Quantities with different cohorts, denominators, input information or hardware cannot substantiate superiority. Paragraph-level claims without a matching test are explicitly unresolved. Manuscript version names and file dates alone do not establish publication order.

## 22. Failure modes and risk assessment

The register reopens the 100 upstream checks and adds failure modes tied to the independent review. It separates source-confirmed logic, historical test results, reproduced arithmetic and open experiments. Highest research risks include treating a slice as a matched baseline, inferring environmental cause without paired observations, reporting healthy-dominated severity as field performance, mistaking bounded loss for conversational capability, and promoting a progression model that loses to persistence.

## 23. Research limitations

This is a non-interfering artifact audit with an explicit live-run cutoff. Current weights, checkpoint resume, GPU thermals on a new run, external-site vision generalization and raw pixel correctness were not independently exercised. Counts and arithmetic were recomputed; evaluation scores were traced to artifacts. The text sample uses short excerpts from six documents per shard; single-reviewer judgments and small strata limit precision. Licenses and source labels require review against original rights statements. No uncontrolled external file crawl, file deletion or remote-worker probe was required.



## 24. Remaining implementation requirements

Persist per-example vision predictions with true labels, image IDs, logits, severity provenance and checkpoint digest. Publish per-class and per-crop metrics, calibration error and confidence intervals by independent group. Obtain genuine paired field observations before fitting MCCE. Introduce dialogue-held-out SFT and blinded factual review. Publish stable AKM inference-loading and deterministic resume tests after training releases the GPU.

## 25. Deadline completion strategy

For December 2, freeze the known DINO result, prepare a small identifiable held-out vision demonstration, show retrieval with citations and an explicit rejection, and present observed progression beside persistence. Label MCCE outputs and unvalidated scenarios as hypotheses. Keep the repaired AKM on its own gates, export a bounded evaluation only when the training owner releases a checkpoint, and use a retrieval-only fallback if generation fails. The paper comparison can remain open without delaying an honest demonstration.

## 26. Future research directions

Separate cohorts by farm, geography and source family; obtain blinded pathology and severity review. Evaluate paired environmental attribution on held-out sites. Compare progression to persistence with site-cluster confidence intervals and prespecified horizons. Compare Q/K normalization, LR and initialization in one-change ablations when resources permit. Evaluate long-form answers with citation entailment, abstention and factual panels spanning multiple crops.



## 27. Final scientific conclusion

What works today is image classification within the frozen evaluation cohort, local retrieval with traceable answers, and executable scenario modeling. Genuine scientific support exists for measured within-cohort performance and the observed early loss decrease. Causal field diagnosis, superiority to paper baselines, calibrated treatment benefit and ChatGPT-like agricultural conversation remain unestablished. A bounded end-to-end demonstration with component-level provenance is feasible by December 2; deployment to guide farm decisions needs additional prospective evidence.

What has been achieved? Frozen multicrop classification evaluation, local retrieval, two trained v1 language stages, empirical progression evaluation and an early repaired-v2 training trace.

Which original objectives are achieved? A hybrid classifier and five-stage output, custom language-model pretraining, retrieval and executable scenario simulation. Environmental causal validation and field generalization remain open.

Which claims have scientific support? Within-cohort classification and masked severity scores, two-arm retrospective forecasting comparisons, traceable retrieval outputs and bounded decreases in language-model loss.

What is incomplete? Comparable baselines, grade-only evaluation, paired environmental trials, repaired-model SFT/factual evaluation and an app loader for v2.

What exceeds the paper comparably? No demonstrated result meets matched-data, matched-protocol requirements for that claim.

Why did the 111M model fail? Escalating raw gradients accompanied loss regression and repetitive decoding. Numerical amplification is supported; no single causal repair has been isolated.

Is the repaired model learning? Yes for the bounded language objective. Validation CE declined across the recorded gates. Full-epoch stability and factual competence remain open.

Can it converse like ChatGPT? No. Saved direct responses fail elementary factual and follow-up checks. Retrieved fallback answers have separate provenance.

What can be demonstrated by December 2? Recorded held-out classification, indexed evidence with source and rejection, and measured progression against persistence. Use a verified loader before promising live v2 predictions.

What is the safest, fastest completion path? Freeze evidence; rehearse verified routes; gate additional model promotion on a held-out factual panel, long-window stability and a successful restore.

## 28. References

[1] configs/paper_v2.json:3–43; src/phytosim_v2/cvddm.py:46–104; src/phytosim/models.py.

[2] runs/received/DINO/PhytoSim-PaperCVDDM-01/vision-run/eval-test.json:1–26; metrics.jsonl, epoch 16; src/phytosim_v2/losses.py:96–141; metrics_and_tracks.py:64; scripts/train_v2/train_cvddm_v2.py:296–303.

[3] src/phytosim_v2/akm_encdec.py:342–388; scripts/train_v2/train_akm_v2.py:150–230; train_akm_v2_stable.py:356–383; runs/akm-paper-v2/metrics_steps.jsonl:1–70927 and metrics_epochs.jsonl:1; runs/akm-paper-v2-stable01/metrics_evals.jsonl and stability_gate_prechecks.json.

[4] src/phytosim_v2/mcce.py:114–269; data/manifests/images_train.csv, images_val.csv and images_test.csv.

[5] runs/akm-freeze01/nlg_eval_report.json; runs/akm-paper-v2-stable01/track_a_conversational_eval.json; scripts/train_v2/conversation_format.py:15; data/rag/akm_rag_contract.json.

[6] runs/study-evaluation/dpsm_v2_held_site_season.json; runs/study-evaluation/retrospective.json; scripts/train_v2/eval_dpsm_v2.py; src/phytosim_v2/dpsm.py:32–155.

[7] app/streamlit_app.py:171,297,366–401,476,618; scripts/data/phytosim_rag.py.

## 29. Technical appendices

The companion CSVs preserve granular evidence and outstanding checks. vision-measurements.json contains per-split class counts, source totals and label coverage. corpus-measurements.json records raw shard counts and sample IDs. corpus-sample-review.csv contains excerpt labels, sft-measurements.json the sampled turns. REPRODUCIBILITY_MANIFEST.json freezes the audit cutoff, measurements, hashes, archive metadata and regeneration instructions. All paths refer to the project root unless absolute.

The recorded SFT train split includes 35.7% boxed answers. A worked check on the seed-density example gives 180,000/(0.94×0.85)≈225,282 seeds; the arithmetic agrees. Generic farm advice and unsourced product recommendations are outside a diagnostic factual pass. Source affiliation, lexical similarity and an answer containing a citation are insufficient to assign an overall factual accuracy.

![Figure 8. Paper-track AKM with shared embeddings and disjoint prefix/continuation.](figures/encoder-decoder.png)
