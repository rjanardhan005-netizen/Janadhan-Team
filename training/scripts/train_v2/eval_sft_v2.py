"""Evaluate SFT v2 PaperEncoderDecoderAKM checkpoint on sft_eval.jsonl using BLEU-4, ROUGE-L, and BERTScore."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conversation_format import serialize_conversation  # noqa: E402
from phytosim_v2.akm_encdec import PaperEncoderDecoderAKM  # noqa: E402
from phytosim_v2.metrics_and_tracks import evaluate_nlg_corpus  # noqa: E402


@torch.inference_mode()
def generate_reply(model: PaperEncoderDecoderAKM, tok: Tokenizer, user_text: str, device: torch.device, max_new: int = 64) -> str:
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src_ids = serialize_conversation([{"role": "user", "content": user_text}], tok, bos, eos, max_src_tokens=256)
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
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json")
    p.add_argument("--eval-jsonl", type=Path, default=ROOT / "data/processed/sft_v2/sft_eval.jsonl")
    p.add_argument("--output", type=Path, default=ROOT / "runs/akm-paper-v2-sft/sft_eval_report.json")
    p.add_argument("--max-samples", type=int, default=100)
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    tok = Tokenizer.from_file(str(args.tokenizer))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_qknorm = any("q_norm" in k for k in ck["model"])
    model = PaperEncoderDecoderAKM(
        vocab_size=tok.get_vocab_size(),
        width=int(cfg["akm_width"]),
        heads=int(cfg["akm_heads"]),
        encoder_layers=int(cfg["akm_encoder_layers"]),
        decoder_layers=int(cfg["akm_decoder_layers"]),
        ffn_mult=int(cfg["akm_ffn_mult"]),
        dropout=0.0,
        checkpoint_blocks=False,
        qk_norm=bool(cfg.get("akm_qk_norm", has_qknorm)),
        fp32_attn=bool(cfg.get("akm_fp32_attn", has_qknorm)),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    with args.eval_jsonl.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    sample = random.Random(42).sample(rows, min(args.max_samples, len(rows)))

    refs = [r["tgt_text"] for r in sample]
    hyps = [generate_reply(model, tok, r["turns"][0]["content"], device) for r in sample]
    metrics = evaluate_nlg_corpus(refs, hyps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "metrics": metrics}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
