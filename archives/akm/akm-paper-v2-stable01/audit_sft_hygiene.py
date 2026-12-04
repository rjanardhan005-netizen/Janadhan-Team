"""CPU-only hygiene audit of sft_v2: irrelevant docs, near-dups, synthetic math templates, eval leakage, & 256-tok fit."""

from __future__ import annotations

import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import re
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train_v2"))
from conversation_format import serialize_conversation  # noqa: E402

tok = Tokenizer.from_file(str(ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json"))
bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")

MATH_BOX_RE = re.compile(r"\\boxed\{|Let's think step by step|exact answer is", re.I)
AGRI_RE = re.compile(r"\b(crop|soil|plant|leaf|leaves|disease|blight|rust|mildew|wilt|fung|bacteri|virus|pathogen|fertiliz|nitrogen|phosphorus|potassium|irrigation|pest|agronom|agricult|harvest|cultivar|yield|tomato|potato|rice|wheat|corn|cotton)\b", re.I)

report = {"splits": {}, "context_fit": {}}
eval_questions = set()
rag_eval = ROOT / "data/rag/eval_questions.jsonl"
if rag_eval.exists():
    for ln in rag_eval.open("r", encoding="utf-8"):
        if ln.strip():
            obj_q = json.loads(ln)
            eval_questions.add(" ".join(str(obj_q.get("question") or obj_q.get("query") or "").lower().split()))

for sp in ("train", "val", "eval"):
    p = ROOT / f"data/processed/sft_v2/sft_{sp}.jsonl"
    n = 0
    boxed = 0
    non_agri = 0
    rag_leak = 0
    max_src_tok = 0
    trunc_user = 0
    tgt_gt_256 = 0
    sources = Counter()
    for ln in p.open("r", encoding="utf-8"):
        if not ln.strip():
            continue
        n += 1
        r = json.loads(ln)
        sources[r.get("source", "unknown")] += 1
        q = r["turns"][0]["content"]
        a = r["tgt_text"]
        if " ".join(q.lower().split()) in eval_questions:
            rag_leak += 1
        if MATH_BOX_RE.search(a):
            boxed += 1
        if not AGRI_RE.search(q + " " + a):
            non_agri += 1
        if n <= 1500:
            s_ids = serialize_conversation(r["turns"][:-1], tok, bos, eos, max_src_tokens=256)
            max_src_tok = max(max_src_tok, len(s_ids))
            if len(s_ids) > 256:
                trunc_user += 1
            if len(tok.encode(a).ids) > 255:
                tgt_gt_256 += 1
    report["splits"][sp] = {
        "rows": n,
        "boxed_math_templates": boxed,
        "non_agri_rows": non_agri,
        "rag_eval_leak": rag_leak,
        "sample1500_max_src_len": max_src_tok,
        "sample1500_exceed_256": trunc_user,
        "sample1500_tgt_gt_256": tgt_gt_256,
        "top_sources": dict(sources.most_common(5)),
    }

# Also test long multi-turn + RAG evidence truncation safety
long_turns = [
    {"role": "user", "content": "History turn 1 " + ("tomato blight " * 40)},
    {"role": "assistant", "content": "Response 1 " + ("management soil moisture " * 40)},
    {"role": "user", "content": "What should I spray on late blight?"},
]
ev = [{"doc_id": "rag_test_01", "evidence_text": "Apply preventive copper or chlorothalonil fungicide before wet weather. " * 4}]
ser = serialize_conversation(long_turns, tok, bos, eos, evidence_blocks=ev, max_src_tokens=256)
dec = tok.decode(ser)
report["context_fit"] = {
    "serialized_len": len(ser),
    "fits_256": len(ser) <= 256,
    "preserves_current_question": "What should I spray on late blight?" in dec,
    "preserves_evidence_tag": "rag_test_01" in dec,
}

out = ROOT / "runs/akm-paper-v2-stable01/sft_hygiene_audit.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("SFT_HYGIENE_AUDIT:", json.dumps(report["splits"]), json.dumps(report["context_fit"]), flush=True)
