"""Semantic cosine-similarity leakage audit (BGE-small-en-v1.5 on CPU) across Benchmark-40 and Frozen-110 vs training splits."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bge_embedder import BgeSmallEmbedder  # noqa: E402
from eval_v4_unseen_100plus import MULTI_TURN_THREADS, UNSEEN_SINGLE  # noqa: E402
from reproduce_qwen3_bf16_baseline import QUESTIONS as BENCHMARK_40  # noqa: E402


def main() -> None:
    emb = BgeSmallEmbedder(ROOT / "data/rag/models/bge-small-en-v1.5")
    train_rows = [json.loads(l) for l in (ROOT / "data/v4_prepared/expanded_train_v2.jsonl").open("r", encoding="utf-8") if l.strip()]
    train_qs = [r["messages"][0]["content"] for r in train_rows]
    tr_vecs = emb.encode(train_qs, is_query=False, batch_size=128)

    b40_qs = [q for _, _, q in BENCHMARK_40]
    u110_qs = [q for _, _, _, q, _, _, _ in UNSEEN_SINGLE] + [u for _, _, u1, _, u2, _ in MULTI_TURN_THREADS for u in (u1, u2)]

    out = {}
    for label, qs in [("benchmark_40", b40_qs), ("frozen_110", u110_qs)]:
        q_vecs = emb.encode(qs, is_query=False, batch_size=64)
        sims = q_vecs @ tr_vecs.T  # (Q, N_train), already L2-normalized
        max_per_q = sims.max(axis=1)
        argmax_per_q = sims.argmax(axis=1)
        high_pairs = [
            {"eval_q": qs[i], "train_q": train_qs[int(argmax_per_q[i])], "cosine": round(float(max_per_q[i]), 4)}
            for i in range(len(qs)) if float(max_per_q[i]) >= 0.85
        ]
        out[label] = {
            "eval_count": len(qs),
            "train_count": len(train_qs),
            "max_cosine": round(float(max_per_q.max()), 4),
            "mean_max_cosine": round(float(max_per_q.mean()), 4),
            "p95_max_cosine": round(float(np.percentile(max_per_q, 95)), 4),
            "pairs_ge_085": len(high_pairs),
            "high_pairs": high_pairs[:10],
        }

    dest = ROOT / "runs/akm-v4/semantic_leakage_audit.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SEMANTIC_LEAKAGE:", json.dumps({k: {kk: v[kk] for kk in ("eval_count", "max_cosine", "mean_max_cosine", "p95_max_cosine", "pairs_ge_085")} for k, v in out.items()}), flush=True)


if __name__ == "__main__":
    main()
