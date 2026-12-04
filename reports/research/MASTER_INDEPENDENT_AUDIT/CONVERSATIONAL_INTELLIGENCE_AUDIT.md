# Conversational intelligence

Direct Track A generation gives an incorrect definition of photosynthesis and drifts to phosphorus on the follow-up. A later certainty question elicits an unrelated boxed calculation. The RAG wrapper rejects several of these turns, including an unsupported commodity-price request. The saved interaction distinguishes an appropriate refusal from a factual answer. A baseline of 100 SFT examples yields direct BLEU-4 0.249, ROUGE-L 0.460 and BERTScore F1 0.786. These overlap metrics coexist with basic factual errors.

The v2 instruction builder preserves the current question and constructs bounded evidence/history context; the app uses a separately truncated history string. No held-out multi-turn conversations exist in sft_v2 val/eval. Context retention, corrective feedback, uncertainty and citation entailment therefore need dialogue-level grading. A ChatGPT-like conversation is unsupported. [5]

A source-level budget error exists in scripts/train_v2/conversation_format.py: max(48, remaining//2) may exceed the remaining space. With ten free tokens and at least 48 evidence tokens, the function can return 38 tokens over budget. A final length assertion and a long-question test are missing from this path.

The local knowledge base contains source-tagged snippets, a BM25 index, BGE-small embeddings and a FAISS index. The wrapper exposes retrieved evidence, sources, a fallback when generation lacks grounding, and rejection for low relevance. In the recorded 65-positive benchmark Recall@1 is 0.1692 and Recall@3 is 0.6000; five unsupported controls were rejected. Crop/disease-label recall measures a weaker condition than retrieving the expected evidence. A five-example negative set leaves rejection reliability poorly constrained.

In the independent task represented by the saved 100-example NLG evaluation, RAG rejected 90, generated four grounded answers and used evidence fallback six times. RAG BLEU-4 was 0.0380 and BERTScore F1 0.4562. Disagreement with a training-style reference can reflect rejection or fallback. It cannot by itself measure citation correctness. See reports/RAG_KNOWLEDGE_REPORT.md:24, data/rag/eval_questions.jsonl and [5].

The packing helper defaults to 120 evidence words. The final gate scores shared answer/evidence vocabulary. A contradictory answer can reuse the same words; attached source IDs alone do not establish entailment. In the saved 11-turn chat probe the wrapper rejected nine turns and returned retrieved evidence twice. It returned zero accepted AKM-generated answers.

The machine-readable benchmark records class recall@1 of 0.9846 against exact-document recall@1 of 0.1692. Selecting the right disease family seldom guarantees selection of the expected evidence document. See data/rag/akm_rag_contract.json, eval_benchmark.

The Streamlit app has diagnosis, AKM chat, progression simulation and dataset exploration tabs. It discovers local checkpoints and displays model/source status. The chat keeps session state and uses up to four preceding messages truncated to 120 characters each, plus the active question. Source mode changes between direct generation, grounded generation, retrieval fallback and unsupported. A synchronous complete() call precedes rendering, so the stop control cannot establish cancellable token-by-token inference. [7]

The audit did not launch the app or deserialize checkpoints during active training. A working source route and available checkpoint are weaker evidence than a cold-start test of each tab on the exact demonstration machine.

Integration defect found by tracing the live code path: app/streamlit_app.py:140–145 always constructs phytosim.inference.Predictor. Its constructor requires signature and metadata and instantiates only v1 Vision or v1 AKM (src/phytosim/inference.py:13–37). Filename discovery nevertheless offers v2 AKM paths. The v2 training checkpoint contract uses config and model state. The displayed picker therefore does not establish a usable v2 chat or hybrid-vision loader. Demonstrate the synchronized v2 result offline or provide a separately tested matching adapter.
