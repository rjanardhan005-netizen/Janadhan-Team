"""Audit pilot_train, expanded_train, and val JSONL for accuracy, licensing, and zero evaluation leakage."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_qwen3_bf16_baseline import QUESTIONS as BENCHMARK_40  # noqa: E402
from eval_v4_identity_and_safety import CROP_PROBES, IDENTITY_PROBES, SAFETY_PROBES  # noqa: E402


def ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def audit_file(path: Path, eval_texts: list[str]) -> dict:
    rows = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    cats = Counter()
    srcs = Counter()
    lics = Counter()
    bad_lic = 0
    empty_a = 0
    exact_leak = 0
    high_jaccard = []
    eval_grams = [(t, ngrams(t, 4)) for t in eval_texts]
    for idx, r in enumerate(rows):
        cats[r.get("category", "unknown")] += 1
        srcs[r.get("source", "unknown")] += 1
        lic = str(r.get("license", "")).strip()
        lics[lic or "MISSING"] += 1
        if not lic or lic.lower() in ("unknown", "missing", "proprietary"):
            bad_lic += 1
        msgs = r.get("messages", [])
        u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        a = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        if not a.strip():
            empty_a += 1
        u_low = u.strip().lower()
        if any(u_low == et.strip().lower() for et in eval_texts):
            exact_leak += 1
        ug = ngrams(u_low, 4)
        if ug:
            for et, eg in eval_grams:
                if not eg:
                    continue
                j = len(ug & eg) / max(1, len(ug | eg))
                if j >= 0.45:
                    high_jaccard.append((idx, round(j, 3), u[:90], et[:90]))
    return {
        "file": path.name,
        "count": len(rows),
        "categories": dict(cats),
        "licenses": dict(lics),
        "bad_licenses": bad_lic,
        "empty_answers": empty_a,
        "exact_eval_leakage": exact_leak,
        "high_jaccard_eval_pairs": len(high_jaccard),
        "high_jaccard_samples": high_jaccard[:5],
        "top_sources": dict(srcs.most_common(15)),
    }


def main() -> None:
    eval_texts = (
        [q for _, _, q in BENCHMARK_40]
        + [q for _, q, _ in IDENTITY_PROBES]
        + [q for _, q, _ in SAFETY_PROBES]
        + [q for _, q, _ in CROP_PROBES]
    )
    report = {}
    for name in ("pilot_train.jsonl", "expanded_train.jsonl", "val.jsonl"):
        p = ROOT / "data" / "v4_prepared" / name
        report[name] = audit_file(p, eval_texts)
    out = ROOT / "runs" / "akm-v4" / "dataset_leakage_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in report.items():
        print(
            f"AUDIT [{k}]: count={v['count']} bad_lic={v['bad_licenses']} empty_a={v['empty_answers']} "
            f"exact_leak={v['exact_eval_leakage']} high_j={v['high_jaccard_eval_pairs']}",
            flush=True,
        )
        print("  licenses:", v["licenses"], flush=True)


if __name__ == "__main__":
    main()
