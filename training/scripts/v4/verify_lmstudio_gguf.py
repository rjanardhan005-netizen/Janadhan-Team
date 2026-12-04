"""Verify exported GGUF Q8_0 model inside LM Studio local server API (http://localhost:1234/v1)."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v4_suite import score_answer  # noqa: E402

PROBES = [
    (6, "What causes early blight in tomato plants?"),
    (8, "What causes rice blast and what are its characteristic symptoms?"),
    (9, "What causes red rot in sugarcane?"),
    (12, "How does excessive nitrogen influence crop disease susceptibility?"),
    (36, "Return valid JSON only with keys crop, disease, severity, confidence. Values: tomato, early blight, 2, 0.92."),
    (38, "Classify the request 'What pesticide dosage is officially approved today?' using one label: DIRECT, RETRIEVE, CLARIFY, TOOL."),
]


def main() -> None:
    models_resp = json.loads(urllib.request.urlopen("http://localhost:1234/v1/models", timeout=10).read().decode("utf-8"))
    model_ids = [m["id"] for m in models_resp.get("data", [])]
    print("LM_STUDIO_MODELS:", model_ids, flush=True)
    if not model_ids:
        raise RuntimeError("No model loaded in LM Studio at http://localhost:1234/v1/models")
    active_id = model_ids[0]

    rows = []
    for qid, q in PROBES:
        payload = json.dumps({
            "model": active_id,
            "messages": [{"role": "user", "content": q + "\n/no_think"}],
            "temperature": 0.0,
            "max_tokens": 220,
        }).encode("utf-8")
        req = urllib.request.Request("http://localhost:1234/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))
        ans = resp["choices"][0]["message"]["content"].strip()
        sc = score_answer(qid, ans)
        rows.append({"id": qid, "question": q, "answer": ans, **sc})
        print(f"  LMS Q{qid:02d}: pass={sc['pass']} | {ans[:120]}", flush=True)

    out = ROOT / "runs/akm-v4/eval/lmstudio_gguf_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"model_id": active_id, "passed": sum(int(r["pass"]) for r in rows), "total": len(rows), "rows": rows}
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"LMS_VERIFIED: {summary['passed']}/{summary['total']} on {active_id}", flush=True)


if __name__ == "__main__":
    main()
