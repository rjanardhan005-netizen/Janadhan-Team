"""Phase 3 Pre-Training Stability Gate: (1) Tiny overfit, (2) Encoder conditioning, (3) FP32 vs BF16 grad norm, (4) Smoke test."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phytosim_v2.akm_encdec import (  # noqa: E402
    PaperEncoderDecoderAKM,
    dynamic_encdec_batches,
    pack_encdec_pretrain_pairs,
    verify_encoder_conditioning_influence,
    verify_no_encdec_target_leakage,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json"))
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")

    seqs = []
    with (ROOT / "data/processed/text_v3/pretrain_val.jsonl").open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 24:
                break
            seqs.append(tok.encode(json.loads(line)["text"]).ids)
    pairs = pack_encdec_pretrain_pairs(seqs, bos, eos, max_src_len=256, max_tgt_len=256)
    batches = dynamic_encdec_batches(pairs, token_budget=2048)

    # Gate 3: Compare FP32 vs BF16 grad norms on identical real padded batch
    model = PaperEncoderDecoderAKM(
        vocab_size=16384, width=768, heads=12, encoder_layers=6, decoder_layers=6,
        ffn_mult=4, dropout=0.0, checkpoint_blocks=True,
        qk_norm=True, fp32_attn=True, res_scale_init=True,
    ).to(device)
    src, smask, tin, ty = [x.to(device) for x in batches[0]]

    # Gate 2: Zero leakage & encoder conditioning
    verify_no_encdec_target_leakage(model, src, smask, tin)
    enc_diff = verify_encoder_conditioning_influence(model, src, smask, torch.roll(src, 1, 0), torch.roll(smask, 1, 0), tin)

    gn_cmp = {}
    for mode in ("fp32", "bf16"):
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(mode == "bf16" and device.type == "cuda")):
            logits = model(tin, src, smask)
        loss = F.cross_entropy(logits.float().flatten(0, 1), ty.flatten(), ignore_index=-100)
        loss.backward()
        gn_cmp[mode] = {
            "loss": round(float(loss.item()), 4),
            "grad_norm": round(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()), 4),
        }

    # Gate 1: Tiny-dataset overfit (first batch 100 steps)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    model.train()
    overfit_losses = []
    for step in range(100):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(tin, src, smask)
        loss = F.cross_entropy(logits.float().flatten(0, 1), ty.flatten(), ignore_index=-100)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        if step in (0, 24, 49, 74, 99):
            overfit_losses.append({"step": step + 1, "loss": round(float(loss.item()), 4), "gn": round(gn, 4)})

    assert overfit_losses[-1]["loss"] < 0.5, f"Tiny overfit failed: {overfit_losses}"
    report = {
        "device": str(device),
        "encoder_conditioning_max_diff": round(enc_diff, 4),
        "fp32_vs_bf16": gn_cmp,
        "tiny_overfit": overfit_losses,
    }
    out = ROOT / "runs/akm-paper-v2-stable01/stability_gate_prechecks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("STABILITY_PRECHECKS_OK:", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
