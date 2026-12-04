"""Generate complete 40-question side-by-side comparison markdown and summary JSON across Configs A, B, C, D."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "runs/akm-v4/eval"


def load_eval(name: str) -> dict | None:
    p = EVAL_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    configs = [
        ("A: Orig Qwen3-0.6B (Raw)", load_eval("config_A_orig_raw.json")),
        ("B: Orig Qwen3-0.6B + RAG/Ctrl", load_eval("config_B_orig_plus_rag.json")),
        ("C: Full AKM V4 (Raw Model-Only)", load_eval("full_C_sft_raw.json")),
        ("D-LLM: Full AKM V4 + RAG Only", load_eval("full_D_sft_rag_llm_only.json")),
        ("D: Full AKM V4 + RAG + Ctrl", load_eval("full_D_sft_plus_rag.json")),
    ]
    loaded = [(label, d) for label, d in configs if d is not None]
    if not loaded:
        raise RuntimeError("No evaluation JSONs found.")

    lines = ["# Question-by-Question 4-Configuration Comparison (40 Held-Out Questions)\n", "## Summary Metrics\n"]
    lines.append("| Configuration | Overall Score | Model-Only Subset | Ctrl-Assisted Subset | Ag Factual | Evidence Comp | Hallucination Rate | Abstention Acc | Routing Acc | JSON Valid | Avg Latency (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, d in loaded:
        s = d["summary"]
        m_rate = f"{s['llm_generated_pass_rate']:.1%} ({s['llm_generated_count']})" if s.get("llm_generated_pass_rate") is not None else "N/A"
        c_rate = f"{s['controller_override_pass_rate']:.1%} ({s['controller_override_count']})" if s.get("controller_override_pass_rate") is not None else "0 overrides"
        lines.append(
            f"| {label} | **{s['overall_score_100']}%** | {m_rate} | {c_rate} | "
            f"{s['agricultural_factual_accuracy']:.1%} | {s['evidence_grounded_accuracy']:.1%} | "
            f"{s['hallucination_rate']:.1%} | {s['abstention_correctness']:.1%} | "
            f"{s['routing_accuracy']:.1%} | {s['structured_json_valid']} | {s['avg_latency_s']} |"
        )

    lines.append("\n## Per-Question Matrix (Q01–Q40)\n")
    rows_by_cfg = [{r["id"]: r for r in d["rows"]} for _, d in loaded]
    qids = sorted(rows_by_cfg[0].keys())
    hdr = "| Q# | Category | Question | " + " | ".join(lbl.split(":")[0] for lbl, _ in loaded) + " |"
    lines.append(hdr)
    lines.append("|---|---|---|" + "|".join(["---"] * len(loaded)) + "|")
    for qid in qids:
        qrow = rows_by_cfg[0][qid]
        cells = []
        for rmap in rows_by_cfg:
            r = rmap[qid]
            mark = "PASS" if r["pass"] else "FAIL"
            snip = r["answer"].replace("\n", " ").replace("|", "\\|")[:140]
            cells.append(f"**{mark}** (`{r['component']}`): {snip}")
        lines.append(f"| Q{qid:02d} | {qrow['category']} | {qrow['question'].replace('|', '\\|')} | " + " | ".join(cells) + " |")

    out_md = EVAL_DIR / "comparison_40q.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {out_md} ({len(loaded)} configs, {len(qids)} questions)", flush=True)


if __name__ == "__main__":
    main()
