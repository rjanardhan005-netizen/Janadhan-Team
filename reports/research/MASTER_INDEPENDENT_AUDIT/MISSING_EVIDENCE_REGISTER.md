# Missing evidence

**Vision** — Per-image logits, severity provenance, class predictions, actual checkpoint hash and site identifiers. Current held-out JSON contains aggregate metrics; subgroup and calibration results cannot be reconstructed.

**MCCE** — Paired measured image/environment rows and independently adjudicated cause labels. All eight numeric manifest columns are empty.

**AKM** — Controlled Q/K, LR and initialization ablations; held-out self/cross-attention logits. Several changes were applied together; telemetry norms do not isolate attention mechanisms.

**Conversation** — Expert answer rubric, diverse held-out dialogues and per-answer citation entailment. Current held-out SFT examples contain no multi-turn conversations.

**RAG** — Independent natural-query benchmark with document judgments and more unsupported examples. Template queries and five negative cases limit external validity.

**DPSM** — Independent treatment cohorts, grouped uncertainty intervals and forecast MAE for each intervention. Two arms have next-visit RMSE; the other scenario outputs are simulations.

**Hardware** — Failed-run full per-step GPU utilization series, clocks and process-attributed power; matched batch-1 latency. Token throughput alone cannot recover thermal throttling or inference latency.

**Reproducibility** — Root Git revision, trusted immutable checkpoint digests, independent restore and score replay. ZIP inspection and source fingerprints verify only part of the execution chain.
