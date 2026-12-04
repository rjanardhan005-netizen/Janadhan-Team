"""Evaluate Track B (runs/akm-paper-v2-stable01-sft5k/best.pt) on 11 acceptance conversation turns (Direct AKM vs AKM+RAG)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/train_v2"))
sys.path.insert(0, str(ROOT / "scripts/data"))

from conversation_format import serialize_conversation  # noqa: E402
from phytosim_rag import PhytoSimRetriever, answer_with_akm_and_rag  # noqa: E402
from phytosim_v2.akm_encdec import PaperEncoderDecoderAKM  # noqa: E402

CONVO = [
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


@torch.inference_mode()
def generate_turns(model: PaperEncoderDecoderAKM, tok: Tokenizer, turns: list[dict[str, str]], device: torch.device, max_new: int = 80) -> str:
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src_ids = serialize_conversation(turns, tok, bos, eos, max_src_tokens=256)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    smask = torch.ones_like(src, dtype=torch.bool)
    mem, mmask = model.encode(src, smask)
    tgt = [bos]
    for _ in range(max_new):
        tin = torch.tensor([tgt], dtype=torch.long, device=device)
        x = model.drop(model.tokens(tin))
        for blk in model.decoder:
            x = blk(x, mem, mmask)
        h = model.dec_norm(x)
        logits = F.linear(h[:, -1], model.tokens.weight) if model.tie_embeddings else model.lm_head(h[:, -1])
        nxt = int(logits.argmax(dim=-1).item())
        if nxt == eos:
            break
        tgt.append(nxt)
    return tok.decode(tgt[1:])


def main() -> None:
    ck = torch.load(ROOT / "runs/akm-paper-v2-stable01-sft5k/best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    tok = Tokenizer.from_file(str(ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = PaperEncoderDecoderAKM(
        vocab_size=tok.get_vocab_size(),
        width=int(cfg["akm_width"]),
        heads=int(cfg["akm_heads"]),
        encoder_layers=int(cfg["akm_encoder_layers"]),
        decoder_layers=int(cfg["akm_decoder_layers"]),
        ffn_mult=int(cfg["akm_ffn_mult"]),
        dropout=0.0,
        checkpoint_blocks=False,
        qk_norm=True,
        fp32_attn=True,
    ).to(device)
    m.load_state_dict(ck["model"])
    m.eval()

    ret = PhytoSimRetriever()
    history: list[dict[str, str]] = []
    rows = []

    def rag_akm_fn(packed_prompt: str, max_tokens: int) -> str:
        return generate_turns(m, tok, [{"role": "user", "content": packed_prompt}], device, max_new=max_tokens)

    for kind, q, crop in CONVO:
        turns_now = [*history[-4:], {"role": "user", "content": q}] if "followup" in kind else [{"role": "user", "content": q}]
        direct = generate_turns(m, tok, turns_now, device, max_new=80)
        rag_q = f"{history[-2]['content']} {q}" if ("followup" in kind and len(history) >= 2) else q
        rag = answer_with_akm_and_rag(rag_q, retriever=ret, akm_complete_fn=rag_akm_fn, crop=crop, max_tokens=80)
        rows.append({
            "kind": kind,
            "question": q,
            "direct_akm": direct,
            "rag_status": rag["status"],
            "rag_answer": rag["answer"],
            "citations": [c["doc_id"] for c in rag.get("citations", [])],
        })
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": direct if len(direct) > 10 else rag["answer"]})

    out = ROOT / "runs/akm-paper-v2-stable01-sft5k/conversational_acceptance.json"
    out.write_text(json.dumps({"model": "akm-paper-v2-stable01-sft5k (111.82M, step5k+2ep SFT)", "turns": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TRACK_B_CHAT_DONE:", len(rows), flush=True)


if __name__ == "__main__":
    main()
