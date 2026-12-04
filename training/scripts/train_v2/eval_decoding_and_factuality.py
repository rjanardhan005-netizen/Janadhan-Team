"""Independent CPU-safe evaluation of decoding strategies, held-out continuation, and agricultural factual accuracy."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conversation_format import serialize_conversation  # noqa: E402
from phytosim_v2.akm_encdec import PaperEncoderDecoderAKM  # noqa: E402

CONTINUATION_PREFIXES = [
    "Late blight of potato and tomato is caused by the oomycete Phytophthora infestans, which thrives under cool, humid conditions and",
    "Integrated pest management combines cultural practices, resistant cultivars, biological control, and targeted chemical applications to",
    "Nitrogen deficiency typically appears first on older lower leaves as uniform chlorosis because nitrogen is",
    "Crop rotation breaks pathogen life cycles by depriving host-specific fungi, bacteria, and nematodes of",
    "Powdery mildew fungi differ from downy mildews in that they form superficial white mycelium on leaf surfaces and",
]

AGRI_TERMS = {
    "leaf", "leaves", "plant", "crop", "soil", "fungus", "fungal", "bacteria", "bacterial",
    "blight", "rust", "mildew", "rot", "spot", "lesion", "nitrogen", "water", "irrigation",
    "humidity", "airflow", "resistant", "cultivar", "fungicide", "copper", "seed", "root",
    "stem", "fruit", "yield", "pathogen", "disease", "symptom", "manage", "spray", "rotate",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_quality_metrics(text: str, expected_facts: list[str] | None = None) -> dict[str, Any]:
    words = re.findall(r"[a-zA-Z0-9_'-]+", text.lower())
    n = len(words)
    distinct_1 = len(set(words)) / max(1, n)
    bigrams = list(zip(words, words[1:]))
    distinct_2 = len(set(bigrams)) / max(1, len(bigrams)) if bigrams else 0.0
    trigrams = list(zip(words, words[1:], words[2:]))
    tri_counts = Counter(trigrams)
    repeat_3gram_rate = sum(c - 1 for c in tri_counts.values() if c > 1) / max(1, len(trigrams)) if trigrams else 0.0
    agri_hits = sum(1 for w in set(words) if w in AGRI_TERMS)
    fact_hits = 0
    low = text.lower()
    if expected_facts:
        fact_hits = sum(1 for f in expected_facts if f.lower() in low)
    fact_recall = fact_hits / max(1, len(expected_facts)) if expected_facts else None
    coherence = round(max(0.0, min(1.0, (0.5 * distinct_2 + 0.5 * (1.0 - repeat_3gram_rate)) * (1.0 if n >= 6 else n / 6.0))), 4)
    return {
        "words": n,
        "distinct_1": round(distinct_1, 4),
        "distinct_2": round(distinct_2, 4),
        "repeat_3gram_rate": round(repeat_3gram_rate, 4),
        "agri_term_hits": agri_hits,
        "fact_recall": round(fact_recall, 4) if fact_recall is not None else None,
        "coherence_score": coherence,
    }


@torch.inference_mode()
def decode_encdec(
    model: PaperEncoderDecoderAKM,
    tok: Tokenizer,
    src_ids: list[int],
    device: torch.device,
    strategy: str,
    max_new: int = 48,
    seed: int = 42,
) -> str:
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    smask = torch.ones_like(src, dtype=torch.bool)
    mem, mmask = model.encode(src, smask)
    tgt = [bos]
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for _ in range(max_new):
        tin = torch.tensor([tgt], dtype=torch.long, device=device)
        x = model.drop(model.tokens(tin))
        for blk in model.decoder:
            x = blk(x, mem, mmask)
        h = model.dec_norm(x)
        logits = (F.linear(h[:, -1], model.tokens.weight) if model.tie_embeddings else model.lm_head(h[:, -1])).squeeze(0).float()

        if strategy == "repetition_controlled":
            for tid in set(tgt[1:]):
                logits[tid] = logits[tid] / 1.2 if logits[tid] > 0 else logits[tid] * 1.2
            if len(tgt) >= 3:
                prefix = tuple(tgt[-2:])
                for i in range(len(tgt) - 2):
                    if tuple(tgt[i : i + 2]) == prefix:
                        logits[tgt[i + 2]] = -1e9

        if strategy == "greedy":
            nxt = int(logits.argmax().item())
        else:
            temp = 0.8
            probs = F.softmax(logits / temp, dim=-1)
            if strategy in ("top_p", "repetition_controlled"):
                sprobs, sidx = torch.sort(probs, descending=True)
                csum = torch.cumsum(sprobs, dim=-1)
                mask = (csum - sprobs) > 0.90
                sprobs[mask] = 0.0
                sprobs = sprobs / sprobs.sum().clamp(min=1e-9)
                pick = int(torch.multinomial(sprobs.cpu(), 1, generator=gen).item())
                nxt = int(sidx[pick].item())
            else:
                nxt = int(torch.multinomial(probs.cpu(), 1, generator=gen).item())

        if nxt == eos:
            break
        tgt.append(nxt)
    return tok.decode(tgt[1:]).strip()


def load_model(ckpt_path: Path, tok: Tokenizer, device: torch.device) -> tuple[PaperEncoderDecoderAKM, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    has_qk = any("q_norm" in k for k in ck["model"])
    m = PaperEncoderDecoderAKM(
        vocab_size=tok.get_vocab_size(),
        width=int(cfg["akm_width"]),
        heads=int(cfg["akm_heads"]),
        encoder_layers=int(cfg["akm_encoder_layers"]),
        decoder_layers=int(cfg["akm_decoder_layers"]),
        ffn_mult=int(cfg["akm_ffn_mult"]),
        dropout=0.0,
        checkpoint_blocks=False,
        qk_norm=bool(cfg.get("akm_qk_norm", has_qk)),
        fp32_attn=bool(cfg.get("akm_fp32_attn", has_qk)),
    ).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain-ckpt", type=Path, default=ROOT / "runs/akm-paper-v2-stable01/step_5000.pt")
    p.add_argument("--sft-ckpt", type=Path, default=ROOT / "runs/akm-paper-v2-stable01-sft5k/best.pt")
    p.add_argument("--tokenizer", type=Path, default=ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json")
    p.add_argument("--multiturn-eval", type=Path, default=ROOT / "data/processed/sft_v2/multiturn_eval.jsonl")
    p.add_argument("--output", type=Path, default=ROOT / "runs/akm-paper-v2-stable01/decoding_and_factuality_report.json")
    p.add_argument("--max-new", type=int, default=40)
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    device = torch.device("cpu")
    strategies = ["greedy", "temperature", "top_p", "repetition_controlled"]

    pre_m, pre_ck = load_model(args.pretrain_ckpt, tok, device)
    sched = pre_ck.get("scheduler") or {}
    ckpt_info = {
        "path": str(args.pretrain_ckpt),
        "bytes": args.pretrain_ckpt.stat().st_size,
        "sha256": sha256_file(args.pretrain_ckpt),
        "scheduler_last_epoch": sched.get("last_epoch"),
        "scheduler_last_lr": sched.get("_last_lr"),
    }

    cont_rows = []
    for pref in CONTINUATION_PREFIXES:
        src_ids = [bos, *tok.encode(pref).ids[:254], eos]
        dec_out = {}
        for st in strategies:
            txt = decode_encdec(pre_m, tok, src_ids, device, st, max_new=args.max_new)
            dec_out[st] = {"text": txt, "metrics": text_quality_metrics(txt)}
        cont_rows.append({"prefix": pref, "outputs": dec_out})

    del pre_m, pre_ck

    mt_rows = []
    if args.sft_ckpt.exists() and args.multiturn_eval.exists():
        sft_m, _ = load_model(args.sft_ckpt, tok, device)
        convos = [json.loads(ln) for ln in args.multiturn_eval.read_text(encoding="utf-8").splitlines() if ln.strip()][:5]
        for cv in convos:
            hist: list[dict[str, str]] = []
            turn_evals = []
            for t in cv["turns"]:
                if t["role"] == "user":
                    hist.append(t)
                else:
                    src_ids = serialize_conversation(hist, tok, bos, eos, max_src_tokens=256)
                    per_st = {}
                    for st in strategies:
                        txt = decode_encdec(sft_m, tok, src_ids, device, st, max_new=args.max_new)
                        per_st[st] = {"text": txt, "metrics": text_quality_metrics(txt, t.get("expected_facts"))}
                    turn_evals.append({"user": hist[-1]["content"], "expected_facts": t.get("expected_facts"), "strategies": per_st})
                    hist.append({"role": "assistant", "content": t["content"]})
            mt_rows.append({"id": cv["id"], "crop": cv["crop"], "turns": turn_evals})

    summary = {"continuation": {}, "multiturn_sft": {}}
    for st in strategies:
        c_mets = [r["outputs"][st]["metrics"] for r in cont_rows]
        summary["continuation"][st] = {
            "avg_distinct_1": round(sum(m["distinct_1"] for m in c_mets) / len(c_mets), 4),
            "avg_repeat_3gram": round(sum(m["repeat_3gram_rate"] for m in c_mets) / len(c_mets), 4),
            "avg_agri_hits": round(sum(m["agri_term_hits"] for m in c_mets) / len(c_mets), 2),
            "avg_coherence": round(sum(m["coherence_score"] for m in c_mets) / len(c_mets), 4),
        }
        if mt_rows:
            m_mets = [t["strategies"][st]["metrics"] for r in mt_rows for t in r["turns"]]
            summary["multiturn_sft"][st] = {
                "avg_distinct_1": round(sum(m["distinct_1"] for m in m_mets) / len(m_mets), 4),
                "avg_repeat_3gram": round(sum(m["repeat_3gram_rate"] for m in m_mets) / len(m_mets), 4),
                "avg_agri_hits": round(sum(m["agri_term_hits"] for m in m_mets) / len(m_mets), 2),
                "avg_fact_recall": round(sum(m["fact_recall"] or 0.0 for m in m_mets) / len(m_mets), 4),
                "avg_coherence": round(sum(m["coherence_score"] for m in m_mets) / len(m_mets), 4),
            }

    report = {
        "checkpoint": ckpt_info,
        "sft_checkpoint": str(args.sft_ckpt) if args.sft_ckpt.exists() else None,
        "summary": summary,
        "continuations": cont_rows,
        "multiturn_eval": mt_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"checkpoint": ckpt_info, "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
