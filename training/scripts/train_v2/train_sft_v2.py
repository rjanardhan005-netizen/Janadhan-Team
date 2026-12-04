"""Conversational SFT trainer for PaperEncoderDecoderAKM (RTX 4050 6GB compatible, multi-turn ready)."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conversation_format import serialize_conversation  # noqa: E402
from phytosim_v2.akm_encdec import PaperEncoderDecoderAKM, dynamic_encdec_batches  # noqa: E402

MATH_BOX_RE = re.compile(r"\\boxed\{|Let's think step by step|exact answer is", re.I)


def encode_sft_pairs(
    jsonl_path: Path,
    tok: Tokenizer,
    bos: int,
    eos: int,
    max_src: int = 256,
    max_tgt: int = 256,
    max_rows: int | None = None,
    exclude_math_templates: bool = False,
) -> list[tuple[list[int], list[int], list[int]]]:
    pairs: list[tuple[list[int], list[int], list[int]]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if max_rows and i >= max_rows:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if exclude_math_templates and MATH_BOX_RE.search(str(row.get("tgt_text") or "")):
                continue
            turns = row.get("turns") or []
            history: list[dict[str, str]] = []
            for t in turns:
                if t["role"] == "user":
                    history.append(t)
                elif t["role"] == "assistant" and history and history[-1]["role"] == "user":
                    src_ids = serialize_conversation(history, tok, bos, eos, max_src_tokens=max_src)
                    ans_ids = tok.encode(t["content"]).ids[: max_tgt - 1]
                    if len(ans_ids) >= 2:
                        tgt_in = [bos, *ans_ids]
                        tgt_y = [*ans_ids, eos]
                        pairs.append((src_ids, tgt_in[:max_tgt], tgt_y[:max_tgt]))
                    history.append(t)
    return pairs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/paper_v2.json")
    p.add_argument("--work", type=Path, default=ROOT / "runs/akm-paper-v2-sft")
    p.add_argument("--init", type=Path, required=True, help="Pretrained PaperEncoderDecoderAKM checkpoint")
    p.add_argument("--tokenizer", type=Path, default=ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json")
    p.add_argument("--sft-dir", type=Path, default=ROOT / "data/processed/sft_v2")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--token-budget", type=int, default=2048)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--exclude-math-templates", action="store_true", help="Filter out \\boxed{} synthetic math templates")
    args = p.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(args.tokenizer))
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")

    train_pairs = encode_sft_pairs(args.sft_dir / "sft_train.jsonl", tok, bos, eos, exclude_math_templates=args.exclude_math_templates)
    val_pairs = encode_sft_pairs(args.sft_dir / "sft_val.jsonl", tok, bos, eos, max_rows=1000, exclude_math_templates=args.exclude_math_templates)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True

    init_ck = torch.load(args.init, map_location="cpu", weights_only=False)
    icfg = init_ck.get("config") or cfg
    model = PaperEncoderDecoderAKM(
        vocab_size=tok.get_vocab_size(),
        width=int(icfg.get("akm_width", 768)),
        heads=int(icfg.get("akm_heads", 12)),
        encoder_layers=int(icfg.get("akm_encoder_layers", 6)),
        decoder_layers=int(icfg.get("akm_decoder_layers", 6)),
        ffn_mult=int(icfg.get("akm_ffn_mult", 4)),
        dropout=0.10,
        checkpoint_blocks=True,
        qk_norm=bool(icfg.get("akm_qk_norm", False)),
        fp32_attn=bool(icfg.get("akm_fp32_attn", False)),
    ).to(device)
    model.load_state_dict(init_ck["model"])
    del init_ck

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5, fused=True if amp else None)
    args.work.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    batches = dynamic_encdec_batches(train_pairs, token_budget=args.token_budget)
    val_batches = dynamic_encdec_batches(val_pairs, token_budget=args.token_budget)

    for ep in range(args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        steps = 0
        for bi, b in enumerate(batches):
            if args.max_steps and steps >= args.max_steps:
                break
            src, smask, tin, ty = [x.to(device, non_blocking=True) for x in b]
            with torch.autocast(device.type, dtype=dtype, enabled=amp):
                logits = model(tin, src, smask)
                loss = F.cross_entropy(logits.flatten(0, 1), ty.flatten(), ignore_index=-100) / args.accum
            loss.backward()
            if (bi + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1

        model.eval()
        vloss, vtok = 0.0, 0
        with torch.inference_mode():
            for vb in val_batches:
                src, smask, tin, ty = [x.to(device, non_blocking=True) for x in vb]
                with torch.autocast(device.type, dtype=dtype, enabled=amp):
                    logits = model(tin, src, smask)
                    l = F.cross_entropy(logits.flatten(0, 1), ty.flatten(), ignore_index=-100, reduction="sum")
                vloss += float(l.item())
                vtok += int((ty != -100).sum().item())
        val_mean = vloss / max(1, vtok)
        print(f"SFT Ep {ep+1}: val_loss={val_mean:.4f} val_ppl={math.exp(min(20.0, val_mean)):.2f}", flush=True)
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": ep + 1, "val_loss": val_mean}, args.work / "last.pt")
        if val_mean < best_val:
            best_val = val_mean
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": ep + 1, "val_loss": val_mean}, args.work / "best.pt")


if __name__ == "__main__":
    main()
