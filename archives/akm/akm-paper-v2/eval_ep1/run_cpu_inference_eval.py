"""Standalone CPU-only inference & scientific evaluation for AKM v2 Epoch-1 weights-only checkpoint."""

from __future__ import annotations

import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from phytosim_v2.akm_encdec import PaperEncoderDecoderAKM  # noqa: E402

OUT_DIR = ROOT / "runs/akm-paper-v2/eval_ep1"
WEIGHTS_PATH = OUT_DIR / "model_ep1_weights_only.pt"
TOK_PATH = ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json"

PROMPTS_20 = [
    "What is photosynthesis?",
    "Why do tomato leaves turn yellow?",
    "What causes late blight in potatoes?",
    "How does humidity affect fungal diseases?",
    "What is bacterial leaf spot?",
    "What causes rice blast?",
    "Explain nitrogen deficiency in plants.",
    "How does soil moisture affect plant health?",
    "What causes powdery mildew?",
    "How can farmers prevent plant diseases?",
    "What is the difference between fungal and bacterial infections?",
    "Why do plants wilt?",
    "What causes citrus greening?",
    "Explain disease severity in plants.",
    "How does temperature influence disease progression?",
    "What is root rot?",
    "Why is crop rotation important?",
    "How does rainfall affect agricultural diseases?",
    "Explain integrated pest management.",
    "What information is required to diagnose an unknown plant disease?",
]

AGRI_TERMS_RE = re.compile(
    r"\b(plant|crop|leaf|leaves|soil|fung|bacteri|virus|pathogen|blight|mildew|rot|wilt|"
    r"disease|moisture|humidity|nitrogen|photosynthes|symptom|yield|farm|pest|rotat|rain)\b",
    re.I,
)


@torch.inference_mode()
def generate_greedy(model: PaperEncoderDecoderAKM, tok: Tokenizer, prompt: str, max_new: int = 48) -> str:
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src_ids = [bos, *tok.encode(prompt).ids[:250]]
    src = torch.tensor([src_ids], dtype=torch.long)
    smask = torch.ones_like(src, dtype=torch.bool)
    mem, mmask = model.encode(src, smask)
    tgt = [bos]
    for _ in range(max_new):
        tin = torch.tensor([tgt], dtype=torch.long)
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


@torch.inference_mode()
def generate_sample(model: PaperEncoderDecoderAKM, tok: Tokenizer, prompt: str, max_new: int = 48, temperature: float = 0.8, top_k: int = 40, seed: int = 417) -> str:
    torch.manual_seed(seed)
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src_ids = [bos, *tok.encode(prompt).ids[:250]]
    src = torch.tensor([src_ids], dtype=torch.long)
    smask = torch.ones_like(src, dtype=torch.bool)
    mem, mmask = model.encode(src, smask)
    tgt = [bos]
    for _ in range(max_new):
        tin = torch.tensor([tgt], dtype=torch.long)
        x = model.drop(model.tokens(tin))
        for blk in model.decoder:
            x = blk(x, mem, mmask)
        h = model.dec_norm(x)
        logits = (F.linear(h[:, -1], model.tokens.weight) if model.tie_embeddings else model.lm_head(h[:, -1]))[0] / max(1e-5, temperature)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[-1]] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1).item())
        if nxt == eos:
            break
        tgt.append(nxt)
    return tok.decode(tgt[1:])


@torch.inference_mode()
def generate_beam(model: PaperEncoderDecoderAKM, tok: Tokenizer, prompt: str, max_new: int = 40, beam_width: int = 3) -> str:
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src_ids = [bos, *tok.encode(prompt).ids[:250]]
    src = torch.tensor([src_ids], dtype=torch.long)
    smask = torch.ones_like(src, dtype=torch.bool)
    mem, mmask = model.encode(src, smask)
    beams: list[tuple[float, list[int], bool]] = [(0.0, [bos], False)]
    for _ in range(max_new):
        cands: list[tuple[float, list[int], bool]] = []
        for score, seq, done in beams:
            if done:
                cands.append((score, seq, True))
                continue
            tin = torch.tensor([seq], dtype=torch.long)
            x = model.drop(model.tokens(tin))
            for blk in model.decoder:
                x = blk(x, mem, mmask)
            h = model.dec_norm(x)
            logits = (F.linear(h[:, -1], model.tokens.weight) if model.tie_embeddings else model.lm_head(h[:, -1]))[0]
            lprobs = torch.log_softmax(logits, dim=-1)
            vals, idxs = torch.topk(lprobs, beam_width)
            for v, ix in zip(vals.tolist(), idxs.tolist()):
                cands.append((score + v, seq + [ix], ix == eos))
        beams = sorted(cands, key=lambda item: item[0] / ((len(item[1]) ** 0.7)), reverse=True)[:beam_width]
        if all(b[2] for b in beams):
            break
    best_seq = [t for t in beams[0][1][1:] if t != eos]
    return tok.decode(best_seq)


def text_stats(text: str, prompt: str) -> dict[str, Any]:
    words = re.findall(r"\w+", text.lower())
    pwords = set(re.findall(r"\w+", prompt.lower())) - {"what", "is", "why", "do", "how", "does", "in", "the", "and", "or", "to", "a", "an", "for", "of", "between", "explain", "can"}
    trigrams = [tuple(words[i : i + 3]) for i in range(max(0, len(words) - 2))]
    rep3 = 1.0 - (len(set(trigrams)) / max(1, len(trigrams))) if trigrams else 0.0
    d1 = len(set(words)) / max(1, len(words)) if words else 0.0
    agri_hits = len(AGRI_TERMS_RE.findall(text))
    overlap = len(set(words) & pwords) / max(1, len(pwords)) if pwords else 0.0
    return {
        "word_count": len(words),
        "distinct_1": round(d1, 4),
        "trigram_rep": round(rep3, 4),
        "agri_term_hits": agri_hits,
        "prompt_keyword_overlap": round(overlap, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    ckpt = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    tok = Tokenizer.from_file(str(TOK_PATH))
    model = PaperEncoderDecoderAKM(
        vocab_size=tok.get_vocab_size(),
        width=int(cfg["akm_width"]),
        heads=int(cfg["akm_heads"]),
        encoder_layers=int(cfg["akm_encoder_layers"]),
        decoder_layers=int(cfg["akm_decoder_layers"]),
        ffn_mult=int(cfg["akm_ffn_mult"]),
        dropout=0.0,
        checkpoint_blocks=False,
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    del ckpt

    # 1. Decoding strategy comparison on 3 representative prompts
    strategy_samples = []
    for pr in [PROMPTS_20[0], PROMPTS_20[2], PROMPTS_20[6]]:
        strategy_samples.append({
            "prompt": pr,
            "greedy": generate_greedy(model, tok, pr, max_new=40),
            "sample_T0.8": generate_sample(model, tok, pr, max_new=40, temperature=0.8),
            "beam_3": generate_beam(model, tok, pr, max_new=40, beam_width=3),
        })

    # 2. All 20 agricultural prompts (greedy + sample_T0.8)
    prompts_out = []
    for i, pr in enumerate(PROMPTS_20, 1):
        g_out = generate_greedy(model, tok, pr, max_new=48)
        s_out = generate_sample(model, tok, pr, max_new=48, temperature=0.8, seed=417 + i)
        prompts_out.append({
            "id": i,
            "prompt": pr,
            "greedy_output": g_out,
            "sample_output": s_out,
            "greedy_stats": text_stats(g_out, pr),
            "sample_stats": text_stats(s_out, pr),
        })

    # 3. Pretraining-aligned text continuation on 5 real val prefixes from text_v3/pretrain_val.jsonl
    completions = []
    with (ROOT / "data/processed/text_v3/pretrain_val.jsonl").open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx >= 5:
                break
            txt = json.loads(line)["text"]
            words = txt.split()
            prefix = " ".join(words[:45])
            gold_cont = " ".join(words[45:90])
            g_cont = generate_greedy(model, tok, prefix, max_new=48)
            s_cont = generate_sample(model, tok, prefix, max_new=48, temperature=0.8, seed=900 + idx)
            completions.append({
                "val_idx": idx,
                "prefix": prefix,
                "gold_continuation": gold_cont,
                "greedy_continuation": g_cont,
                "sample_continuation": s_cont,
                "sample_stats": text_stats(s_cont, prefix),
            })

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "greedy_avg_distinct1": round(sum(r["greedy_stats"]["distinct_1"] for r in prompts_out) / len(prompts_out), 4),
        "greedy_avg_trigram_rep": round(sum(r["greedy_stats"]["trigram_rep"] for r in prompts_out) / len(prompts_out), 4),
        "greedy_avg_agri_hits": round(sum(r["greedy_stats"]["agri_term_hits"] for r in prompts_out) / len(prompts_out), 4),
        "sample_avg_distinct1": round(sum(r["sample_stats"]["distinct_1"] for r in prompts_out) / len(prompts_out), 4),
        "sample_avg_trigram_rep": round(sum(r["sample_stats"]["trigram_rep"] for r in prompts_out) / len(prompts_out), 4),
        "sample_avg_agri_hits": round(sum(r["sample_stats"]["agri_term_hits"] for r in prompts_out) / len(prompts_out), 4),
        "sample_avg_prompt_overlap": round(sum(r["sample_stats"]["prompt_keyword_overlap"] for r in prompts_out) / len(prompts_out), 4),
    }

    payload = {
        "summary": summary,
        "decoding_comparison": strategy_samples,
        "prompts_20": prompts_out,
        "pretraining_continuations": completions,
    }
    (OUT_DIR / "inference_outputs.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("INFERENCE_EVAL_DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
