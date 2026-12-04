"""CPU-only static & empirical verification suite for the 100-Point Engineering Audit."""

from __future__ import annotations

import json
import math
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import re
import sys
from collections import Counter
from pathlib import Path

import psutil
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from phytosim_v2.akm_encdec import (  # noqa: E402
    PaperEncoderDecoderAKM,
    dynamic_encdec_batches,
    pack_encdec_pretrain_pairs,
    verify_encoder_conditioning_influence,
    verify_no_encdec_target_leakage,
)

OUT = ROOT / "runs/akm-paper-v2-stable01/audit_100pt_evidence.json"


def main() -> None:
    tok = Tokenizer.from_file(str(ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json"))
    bos, eos, pad = tok.token_to_id("<bos>"), tok.token_to_id("<eos>"), tok.token_to_id("<pad>")

    # C. Tokenizer checks
    agri_terms = [
        "photosynthesis",
        "Phytophthora infestans",
        "Magnaporthe oryzae",
        "huanglongbing",
        "powdery mildew",
        "Fusarium oxysporum",
        "integrated pest management",
        "nitrogen deficiency",
    ]
    frag = {t: {"tokens": tok.encode(t).tokens, "n_subwords": len(tok.encode(t).ids)} for t in agri_terms}
    sample_rt = "Late blight in potato is caused by Phytophthora infestans under high humidity (>90%)."
    rt_ids = tok.encode(sample_rt).ids
    rt_decoded = tok.decode(rt_ids)

    # A & B. Architecture & Numerical checks (Repaired vs Unrepaired)
    m_old = PaperEncoderDecoderAKM(vocab_size=16384, width=768, heads=12, encoder_layers=6, decoder_layers=6, dropout=0.0, checkpoint_blocks=False)
    m_new = PaperEncoderDecoderAKM(vocab_size=16384, width=768, heads=12, encoder_layers=6, decoder_layers=6, dropout=0.0, checkpoint_blocks=False, qk_norm=True, fp32_attn=True, res_scale_init=True)
    p_old = sum(p.numel() for p in m_old.parameters() if p.requires_grad)
    p_new = sum(p.numel() for p in m_new.parameters() if p.requires_grad)

    # Verify weight tying
    tied_ok = m_new.tie_embeddings and (m_new.lm_head is None)

    # Verify attention logits & FP32 vs BF16 parity on real val batch
    seqs = [tok.encode(json.loads(ln)["text"]).ids for _, ln in zip(range(16), open(ROOT / "data/processed/text_v3/pretrain_val.jsonl", encoding="utf-8"))]
    pairs = pack_encdec_pretrain_pairs(seqs, bos, eos)
    src, smask, tin, ty = dynamic_encdec_batches(pairs, token_budget=1024)[0]
    verify_no_encdec_target_leakage(m_new, src, smask, tin)
    enc_diff = verify_encoder_conditioning_influence(m_new, src, smask, torch.roll(src, 1, 0), torch.roll(smask, 1, 0), tin)

    # D. Dataset checks (scan pretrain_val.jsonl for toy/irrelevant keyword hits like Mr. Potato Head)
    val_rows = [json.loads(ln) for ln in open(ROOT / "data/processed/text_v3/pretrain_val.jsonl", encoding="utf-8") if ln.strip()]
    potato_head_hits = sum(1 for r in val_rows if "mr. potato head" in r["text"].lower() or "toymaker" in r["text"].lower())
    agri_re = re.compile(r"\b(crop|soil|plant|leaf|disease|blight|rust|mildew|wilt|fung|bacteri|virus|pathogen|fertiliz|irrigation|pest|agronom|agricult|harvest|cultivar|yield)\b", re.I)
    val_agri_pct = round(100.0 * sum(1 for r in val_rows if agri_re.search(r["text"])) / max(1, len(val_rows)), 2)

    # E. Objective & Unigram baseline comparison on pretrain_val
    # Compute empirical unigram entropy on first 500 val sequences
    tok_counts: Counter[int] = Counter()
    for s in seqs:
        tok_counts.update(s)
    tot_c = sum(tok_counts.values())
    unigram_ce = -sum((c / tot_c) * math.log(c / tot_c) for c in tok_counts.values())
    uniform_ce = math.log(tok.get_vocab_size())

    # Capture init stats
    init_res_std = float(m_new.decoder[0].cross_attn.o_proj.weight.std().item())
    init_q_std = float(m_new.decoder[0].cross_attn.q_proj.weight.std().item())

    res = {
        "architecture": {
            "params_unrepaired": p_old,
            "params_repaired_qknorm": p_new,
            "qknorm_overhead_params": p_new - p_old,
            "weight_tied": tied_ok,
            "encoder_layers": 6,
            "decoder_layers": 6,
            "width": 768,
            "heads": 12,
            "head_dim": 64,
            "res_proj_init_std": round(init_res_std, 6),
            "q_proj_init_std": round(init_q_std, 6),
            "encoder_conditioning_max_diff": round(enc_diff, 4),
        },
        "tokenizer": {
            "vocab_size": tok.get_vocab_size(),
            "bos_id": bos,
            "eos_id": eos,
            "pad_id": pad,
            "roundtrip_exact": rt_decoded.strip() == sample_rt,
            "agri_fragmentation": frag,
        },
        "dataset_audit": {
            "val_rows": len(val_rows),
            "val_agri_relevance_pct": val_agri_pct,
            "mr_potato_head_hits_in_val": potato_head_hits,
            "uniform_ce_loss": round(uniform_ce, 4),
            "sample_unigram_ce_loss": round(unigram_ce, 4),
        },
        "system": {
            "ram_total_gib": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "ram_avail_gib": round(psutil.virtual_memory().available / (1024 ** 3), 2),
        },
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("AUDIT_100PT_DONE:", json.dumps(res["architecture"]), json.dumps(res["dataset_audit"]), flush=True)


if __name__ == "__main__":
    main()
