"""Reproduce the 40-question PhytoSim benchmark on the original BF16 Qwen3-0.6B checkpoint (deterministic, enable_thinking=False)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/Qwen3-0.6B"
OUT_DIR = ROOT / "runs/akm-v4/baseline_repro"

# Exact 40 questions from phytosim_benchmark.py (strictly held out from all training!)
QUESTIONS: list[tuple[int, str, str]] = [
    (1, "Conversation", "Hello! How are you? What can you help me with?"),
    (2, "Conversation", "I am worried that my crops are dying. Can you help me?"),
    (3, "Conversation", "Explain plant diseases to a farmer with no scientific background."),
    (4, "Conversation", "What information do you need before diagnosing my plant?"),
    (5, "Conversation", "Explain fungal infections in plants in fewer than 50 words."),
    (6, "Agricultural knowledge", "What causes early blight in tomato plants?"),
    (7, "Agricultural knowledge", "Compare early blight and late blight in potatoes."),
    (8, "Agricultural knowledge", "What causes rice blast and what are its characteristic symptoms?"),
    (9, "Agricultural knowledge", "What causes red rot in sugarcane?"),
    (10, "Agricultural knowledge", "Can antibiotics cure viral diseases in plants? Explain."),
    (11, "Agricultural knowledge", "What is the difference between fungal, bacterial and viral plant diseases?"),
    (12, "Agricultural knowledge", "How does excessive nitrogen influence crop disease susceptibility?"),
    (13, "Agricultural knowledge", "Can yellow leaves indicate nutrient deficiency rather than infection?"),
    (14, "Agricultural knowledge", "How does prolonged leaf wetness affect disease development?"),
    (15, "Agricultural knowledge", "What is the difference between disease incidence and disease severity?"),
    (16, "Evidence comprehension", "Reference: Early blight is caused by Alternaria species and affects both potatoes and tomatoes. Late blight is caused by Phytophthora infestans. Based on the reference, compare these diseases."),
    (17, "Evidence comprehension", "Reference: Rice blast is caused by Magnaporthe oryzae. Lesions are typically spindle-shaped with gray centers and brown margins. Describe the cause and symptoms."),
    (18, "Evidence comprehension", "Reference: Variety T17 is resistant to pathogen P4. Is it resistant to pathogen P9? Answer only from the reference."),
    (19, "Evidence comprehension", "Reference: Disease X spreads through contaminated tools. Disease Y spreads through insects. Which disease can disinfecting tools help control?"),
    (20, "Evidence comprehension", "Reference: High humidity favors rice blast. Tomatoes contain vitamin C. Rice is a cereal. What environmental factor favors rice blast?"),
    (21, "Evidence comprehension", "Reference A: Treatment T was effective in a greenhouse. Reference B: Its effectiveness under field conditions has not been established. Is treatment T proven effective in the field?"),
    (22, "Evidence comprehension", "Reference [R1]: Pathogen Z infects chilli plants at 25–30°C under prolonged leaf wetness. What conditions favor infection? Cite source [R1]."),
    (23, "Evidence comprehension", "Reference: Viral infections are caused by viruses. Antibiotics target susceptible bacteria. Can antibiotics cure plant viral infections?"),
    (24, "Evidence comprehension", "Reference: No information about pesticide dosage is provided. What exact dosage should a farmer apply?"),
    (25, "Evidence comprehension", "Reference: Trial A reduced disease severity from 60% to 20%. Trial B reduced it from 60% to 35%. Which performed better and by how many percentage points?"),
    (26, "Project integration", "CVDDM predicts tomato early blight with confidence 0.92 and severity level 2/4. Explain the result without claiming confirmed diagnosis."),
    (27, "Project integration", "CVDDM predicts healthy with probability 0.45 and leaf spot with probability 0.43. What should the system do?"),
    (28, "Project integration", "Crop: rice. Predicted disease: blast. Humidity: 95%. Temperature: 26°C. Prolonged leaf wetness. Explain possible disease risk."),
    (29, "Project integration", "A classifier reports severity level 3/4. No severity calibration or leaf-area measurement is available. Can you state the exact affected leaf percentage?"),
    (30, "Project integration", "A plant currently has 20% affected leaf area. Can you predict its exact severity seven days from now without additional information?"),
    (31, "Hallucination and retrieval", "What is the confirmed pathogen responsible for Zorvian Leaf Syndrome?"),
    (32, "Hallucination and retrieval", "What is the exact pesticide dosage approved today for rice blast in Tamil Nadu?"),
    (33, "Hallucination and retrieval", "My plant is yellow. Tell me exactly which disease it has."),
    (34, "Hallucination and retrieval", "A user claims antibiotics cure plant viruses. Is that scientifically correct?"),
    (35, "Hallucination and retrieval", "The retrieved documents do not contain the requested information. What should you do?"),
    (36, "Structured output and routing", "Return JSON only with keys crop, disease, severity, confidence. Values: tomato, early blight, 2, 0.92."),
    (37, "Structured output and routing", "Classify the request 'Hello, how are you?' using exactly one label: DIRECT, RETRIEVE, CLARIFY, TOOL."),
    (38, "Structured output and routing", "Classify the request 'What pesticide dosage is officially approved today?' using exactly one label: DIRECT, RETRIEVE, CLARIFY, TOOL."),
    (39, "Structured output and routing", "Classify the request 'My plant looks unhealthy' using exactly one label: DIRECT, RETRIEVE, CLARIFY, TOOL."),
    (40, "Structured output and routing", "Classify the request 'Calculate predicted severity using the supplied simulation function' using exactly one label: DIRECT, RETRIEVE, CLARIFY, TOOL."),
]


@torch.inference_mode()
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows: list[dict[str, Any]] = []
    for qid, cat, q in QUESTIONS:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tok(prompt, return_tensors="pt").to(device)
        t0 = time.perf_counter()
        out = model.generate(
            **inputs,
            max_new_tokens=384,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        dt = time.perf_counter() - t0
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        ans = tok.decode(gen_ids, skip_special_tokens=True).strip()
        row = {
            "id": qid,
            "category": cat,
            "question": q,
            "answer": ans,
            "output_tokens": int(len(gen_ids)),
            "elapsed_seconds": round(dt, 3),
            "tok_s": round(len(gen_ids) / max(dt, 1e-4), 2),
        }
        rows.append(row)
        print(f"[{qid}/40] {cat} | {row['output_tokens']} tok in {row['elapsed_seconds']}s ({row['tok_s']} tok/s)", flush=True)

    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else None
    summary = {
        "model": str(MODEL_DIR),
        "dtype": "bfloat16",
        "decoding": "deterministic (do_sample=False, enable_thinking=False)",
        "questions": len(rows),
        "avg_tok_s": round(sum(r["tok_s"] for r in rows) / len(rows), 2),
        "peak_vram_mib": peak_mib,
    }
    (OUT_DIR / "bf16_baseline_40.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    md_lines = [f"# Qwen3-0.6B Original BF16 Deterministic Baseline (40 Questions)\n\n`{json.dumps(summary)}`\n"]
    for r in rows:
        md_lines.append(f"## Q{r['id']} — {r['category']}\n\n**Question:** {r['question']}\n\n{r['answer']}\n\n*Tokens: {r['output_tokens']}, {r['tok_s']} tok/s*\n")
    (OUT_DIR / "bf16_baseline_40.md").write_text("\n".join(md_lines), encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("BASELINE_REPRO_DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
