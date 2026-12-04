"""Evaluate completed runs/akm-freeze01/sft-run/best.pt on held-out sft_eval.jsonl using BLEU-4, ROUGE-L, & BERTScore."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "data"))

from phytosim.inference import Predictor  # noqa: E402
from phytosim_v2.metrics_and_tracks import evaluate_nlg_corpus  # noqa: E402
from phytosim_rag import PhytoSimRetriever, answer_with_akm_and_rag  # noqa: E402


def main() -> None:
    ckpt = ROOT / "runs/akm-freeze01/sft-run/best.pt"
    eval_path = ROOT / "data/processed/text/sft_eval.jsonl"
    out_path = ROOT / "runs/akm-freeze01/nlg_eval_report.json"

    with eval_path.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rng = random.Random(42)
    sample = rng.sample(rows, min(100, len(rows)))

    model = Predictor(ckpt)
    retriever = PhytoSimRetriever()

    refs: list[str] = []
    hyps_direct: list[str] = []
    hyps_rag: list[str] = []
    statuses: dict[str, int] = {}

    for r in sample:
        q = r["instruction"]
        if r.get("input"):
            q = f"{q}\n{r['input']}"
        refs.append(r["output"])
        hyps_direct.append(model.complete(q, max_tokens=64) or "")
        rag_res = answer_with_akm_and_rag(q, retriever=retriever, akm_complete_fn=model.complete, max_tokens=64)
        st = rag_res["status"]
        statuses[st] = statuses.get(st, 0) + 1
        hyps_rag.append(rag_res.get("answer") or "")

    direct_metrics = evaluate_nlg_corpus(refs, hyps_direct)
    rag_metrics = evaluate_nlg_corpus(refs, hyps_rag)

    report = {
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "eval_file": str(eval_path.relative_to(ROOT)),
        "sample_count": len(sample),
        "akm_direct": direct_metrics,
        "akm_plus_rag": rag_metrics,
        "rag_status_counts": statuses,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
