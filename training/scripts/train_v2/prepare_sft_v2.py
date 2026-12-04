"""Prepare diverse, deduplicated, license-attributed ChatGPT-style SFT v2 dataset for PaperEncoderDecoderAKM."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
V2_TEXT = ROOT / "data/processed/text"
RAG_DOCS = ROOT / "data/rag/documents.jsonl"
RAG_EVAL = ROOT / "data/rag/eval_questions.jsonl"
OUT_DIR = ROOT / "data/processed/sft_v2"


def norm_hash(text: str) -> str:
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 12]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blocked: set[str] = set()
    if RAG_EVAL.exists():
        with RAG_EVAL.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    blocked.add(norm_hash(json.loads(line).get("question", "")))

    seen: set[str] = set()
    stats: dict[str, Any] = {"splits": {}, "styles": Counter(), "licenses": Counter(), "sources": Counter(), "dedup_dropped": 0}

    rag_by_crop: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if RAG_DOCS.exists():
        with RAG_DOCS.open("r", encoding="utf-8") as rf:
            for rline in rf:
                if rline.strip():
                    d = json.loads(rline)
                    if d.get("crop") and (d.get("text") or d.get("evidence_text")):
                        rag_by_crop[str(d["crop"])].append(d)

    for split in ("train", "val", "eval"):
        src_path = V2_TEXT / f"sft_{split}.jsonl"
        out_path = OUT_DIR / f"sft_{split}.jsonl"
        kept = 0
        with src_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
            def write_rec(rec: dict[str, Any], style: str) -> None:
                nonlocal kept
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
                stats["styles"][style] += 1
                stats["licenses"][rec["license"]] += 1
                stats["sources"][rec["source"]] += 1

            for idx, line in enumerate(fin):
                if not line.strip():
                    continue
                row = json.loads(line)
                q = str(row.get("instruction") or "").strip()
                inp = str(row.get("input") or "").strip()
                user_msg = f"{q}\n{inp}".strip() if inp else q
                ans = str(row.get("output") or "").strip()
                if len(user_msg) < 8 or len(ans) < 8:
                    continue
                h = norm_hash(f"{user_msg} || {ans}")
                if h in seen or norm_hash(user_msg) in blocked:
                    stats["dedup_dropped"] += 1
                    continue
                seen.add(h)
                write_rec({
                    "id": row.get("id") or f"sft_v2_{split}_{idx}",
                    "group": row.get("group") or row.get("document_id") or f"sft_v2_{split}_{idx}",
                    "turns": [{"role": "user", "content": user_msg}, {"role": "assistant", "content": ans}],
                    "src_text": f"User: {user_msg}\nAssistant:",
                    "tgt_text": ans,
                    "crops": row.get("crops") or [],
                    "source": str(row.get("source") or "unknown"),
                    "license": str(row.get("license") or "unknown"),
                }, "direct_qa")

            if split == "train" and rag_by_crop:
                # 1. Grounded multi-turn diagnostic + short/detailed + step-by-step + citation examples from RAG
                # Cap ### Markdown-header examples (<= 250, <= 8/crop) and filter raw pesticide dosage tables
                # so SFT does not overfit "### Crop — Disease" prefixes.
                mt_count = 0
                raw_table_re = re.compile(r"MODE-OF-ACTION GROUP|fl oz/acre|COMMENTS:", re.IGNORECASE)
                for crop, docs in sorted(rag_by_crop.items()):
                    seen_dis: set[str] = set()
                    pair_pool: list[dict[str, Any]] = []
                    crop_mt = 0
                    for r_idx, d in enumerate(docs):
                        dis = str(d.get("disease") or "").replace("_", " ").strip()
                        ev = str(d.get("text") or d.get("evidence_text") or "").strip()
                        doc_id = str(d.get("doc_id") or f"rag_{crop}_{r_idx}")
                        if not dis or len(ev) < 60 or raw_table_re.search(ev):
                            continue
                        sents = _sentences(ev)
                        short_ans = sents[0] if sents else ev[:180]
                        lic = str(d.get("license") or "CC-BY-4.0")
                        org = str(d.get("source_organization") or d.get("source") or "extension_rag")

                        u1 = f"What should I know about {dis} in {crop}?"
                        if mt_count < 250 and crop_mt < 8 and norm_hash(f"{u1} || {ev}") not in seen and norm_hash(u1) not in blocked:
                            seen.add(norm_hash(f"{u1} || {ev}"))
                            md_detailed = (
                                f"### {crop.title()} — {dis.title()}\n\n"
                                f"- **Overview:** {short_ans}\n"
                                f"- **Details:** {ev}\n"
                                f"- **Source:** `{doc_id}` ({org})"
                            )
                            write_rec({
                                "id": f"sft_v2_mt_{crop}_{r_idx}",
                                "group": doc_id,
                                "turns": [
                                    {"role": "user", "content": u1},
                                    {"role": "assistant", "content": short_ans},
                                    {"role": "user", "content": "Explain it in more detail with source citation."},
                                    {"role": "assistant", "content": md_detailed},
                                ],
                                "src_text": f"User: {u1}\nAssistant:",
                                "tgt_text": short_ans,
                                "crops": [crop],
                                "source": org,
                                "license": lic,
                            }, "multiturn_markdown_citation")
                            mt_count += 1
                            crop_mt += 1

                        if dis not in seen_dis and len(sents) >= 2:
                            seen_dis.add(dis)
                            pair_pool.append({"dis": dis, "short": short_ans, "doc_id": doc_id, "org": org, "lic": lic})
                            steps_md = f"For {dis} in {crop}, follow these management steps:\n\n" + "\n".join(
                                f"{k + 1}. {s}" for k, s in enumerate(sents[:3])
                            ) + f"\n\n*Evidence: [{doc_id}]*"
                            uq = f"Give me a step-by-step plan for {dis} in {crop}."
                            if norm_hash(f"{uq} || {steps_md}") not in seen:
                                seen.add(norm_hash(f"{uq} || {steps_md}"))
                                write_rec({
                                    "id": f"sft_v2_steps_{crop}_{r_idx}",
                                    "group": doc_id,
                                    "turns": [{"role": "user", "content": uq}, {"role": "assistant", "content": steps_md}],
                                    "src_text": f"User: {uq}\nAssistant:",
                                    "tgt_text": steps_md,
                                    "crops": [crop],
                                    "source": org,
                                    "license": lic,
                                }, "step_by_step_plan")

                    # 2. Markdown comparison tables between two diseases of the same crop
                    if len(pair_pool) >= 2:
                        a, b = pair_pool[0], pair_pool[1]
                        tbl_q = f"Compare {a['dis']} and {b['dis']} in {crop} in a table."
                        tbl_a = (
                            f"| Condition | Key Evidence Summary | Source |\n"
                            f"| :--- | :--- | :--- |\n"
                            f"| **{a['dis'].title()}** | {a['short']} | `{a['doc_id']}` |\n"
                            f"| **{b['dis'].title()}** | {b['short']} | `{b['doc_id']}` |"
                        )
                        if norm_hash(f"{tbl_q} || {tbl_a}") not in seen:
                            seen.add(norm_hash(f"{tbl_q} || {tbl_a}"))
                            write_rec({
                                "id": f"sft_v2_tbl_{crop}",
                                "group": f"tbl_{crop}",
                                "turns": [{"role": "user", "content": tbl_q}, {"role": "assistant", "content": tbl_a}],
                                "src_text": f"User: {tbl_q}\nAssistant:",
                                "tgt_text": tbl_a,
                                "crops": [crop],
                                "source": a["org"],
                                "license": a["lic"],
                            }, "comparison_table")

                # 3. Clarification & Unsupported-question abstention examples (grounded engineering behavior)
                abstentions = [
                    (
                        "Why are my plant leaves turning yellow?",
                        "Leaf yellowing (chlorosis) has multiple causes. Could you clarify: (1) which crop it is, (2) whether older lower leaves or young upper leaves are affected first, and (3) whether spots, lesions, or wilting are visible?",
                        "clarification",
                    ),
                    (
                        "What is the exact chemical dosage for a crop not covered in the verified database?",
                        "I cannot verify an exact chemical dosage without a confirmed crop-disease diagnosis and verified extension label. Please provide the crop, observed symptoms, or consult your local agricultural extension office.",
                        "uncertainty_abstention",
                    ),
                    (
                        "Can you predict tomorrow's exact stock price for wheat futures?",
                        "Unsupported request: PhytoSim AKM is strictly limited to plant disease diagnosis, agronomy, and crop management supported by verified agricultural evidence.",
                        "unsupported_rejection",
                    ),
                ]
                for ai, (uq, ua, sty) in enumerate(abstentions):
                    write_rec({
                        "id": f"sft_v2_guard_{ai}",
                        "group": f"guard_{ai}",
                        "turns": [{"role": "user", "content": uq}, {"role": "assistant", "content": ua}],
                        "src_text": f"User: {uq}\nAssistant:",
                        "tgt_text": ua,
                        "crops": [],
                        "source": "PhytoSim Safety & Grounding Policy",
                        "license": "Apache-2.0",
                    }, sty)

        stats["splits"][split] = kept

    stats["styles"] = dict(stats["styles"])
    stats["licenses"] = dict(stats["licenses"])
    stats["sources"] = dict(stats["sources"])
    (OUT_DIR / "sft_v2_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("SFT_V2_PREPARED:", json.dumps(stats["splits"]), "styles=", json.dumps(stats["styles"]), flush=True)


if __name__ == "__main__":
    main()
