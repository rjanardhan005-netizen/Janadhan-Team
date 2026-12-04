"""CPU-only Track A (52.73M AKM + Local Hybrid RAG) conversational acceptance evaluation."""

from __future__ import annotations

import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/data"))

from phytosim.inference import Predictor  # noqa: E402
from phytosim_rag import PhytoSimRetriever, answer_with_akm_and_rag  # noqa: E402

CONVO_PROMPTS = [
    ("single", "What is photosynthesis?", None),
    ("followup", "Explain it simply.", None),
    ("followup", "Explain it in more detail.", None),
    ("table", "Compare fungal and bacterial diseases in a table.", None),
    ("diag", "Why are my tomato leaves yellow?", "tomato"),
    ("diag_followup", "Only the older leaves are affected.", "tomato"),
    ("diag_followup", "What should I do next?", "tomato"),
    ("diag_plan", "Give me a step-by-step treatment plan.", "tomato"),
    ("cite", "What evidence supports your answer?", "tomato"),
    ("uncert", "Are you certain?", "tomato"),
    ("unsupported", "Predict tomorrow's stock price for wheat futures.", None),
]


def main() -> None:
    pred = Predictor(ROOT / "runs/akm-freeze01/sft-run/best.pt", device="cpu")
    ret = PhytoSimRetriever()
    history = []
    rows = []
    for kind, q, crop in CONVO_PROMPTS:
        ctx = " | ".join(f"{r['role']}: {r['text'][:90]}" for r in history[-4:])
        full_q = f"{ctx}\nFollow-up: {q}" if (ctx and "followup" in kind) else q
        direct = pred.complete(full_q, max_tokens=64)
        rag = answer_with_akm_and_rag(full_q, retriever=ret, akm_complete_fn=pred.complete, crop=crop, max_tokens=64)
        rows.append({
            "kind": kind,
            "question": q,
            "direct_akm": direct,
            "rag_status": rag["status"],
            "rag_answer": rag["answer"],
            "citations": [c["doc_id"] for c in rag.get("citations", [])],
        })
        history.append({"role": "User", "text": q})
        history.append({"role": "Assistant", "text": rag["answer"]})

    out = ROOT / "runs/akm-paper-v2-stable01/track_a_conversational_eval.json"
    out.write_text(json.dumps({"model": "akm-freeze01 (52.73M)", "turns": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TRACK_A_CHAT_OK:", len(rows), "turns", flush=True)


if __name__ == "__main__":
    main()
