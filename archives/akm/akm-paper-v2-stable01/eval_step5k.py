"""Evaluate runs/akm-paper-v2-stable01/step_5000.pt on real held-out continuations & agricultural prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from phytosim_v2.akm_encdec import PaperEncoderDecoderAKM  # noqa: E402

PROMPTS = [
    "What is photosynthesis?",
    "Why do tomato leaves turn yellow?",
    "What causes late blight in potatoes?",
    "How does humidity affect fungal diseases?",
    "Explain nitrogen deficiency in plants.",
    "What causes powdery mildew?",
    "How can farmers prevent plant diseases?",
    "What is root rot?",
    "Why is crop rotation important?",
    "Explain integrated pest management.",
]


@torch.inference_mode()
def gen(model: PaperEncoderDecoderAKM, tok: Tokenizer, prompt: str, device: torch.device, sample: bool = False, seed: int = 417) -> str:
    if sample:
        torch.manual_seed(seed)
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src = torch.tensor([[bos, *tok.encode(prompt).ids[:200], eos]], dtype=torch.long, device=device)
    smask = torch.ones_like(src, dtype=torch.bool)
    mem, mmask = model.encode(src, smask)
    tgt = [bos]
    for _ in range(48):
        tin = torch.tensor([tgt], dtype=torch.long, device=device)
        x = model.drop(model.tokens(tin))
        for blk in model.decoder:
            x = blk(x, mem, mmask)
        h = model.dec_norm(x)
        logits = (F.linear(h[:, -1], model.tokens.weight) if model.tie_embeddings else model.lm_head(h[:, -1]))[0]
        if sample:
            logits = logits / 0.8
            v, _ = torch.topk(logits, 40)
            logits[logits < v[-1]] = float("-inf")
            nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
        else:
            nxt = int(logits.argmax(dim=-1).item())
        if nxt == eos:
            break
        tgt.append(nxt)
    return tok.decode(tgt[1:])


def main() -> None:
    ck = torch.load(ROOT / "runs/akm-paper-v2-stable01/step_5000.pt", map_location="cpu", weights_only=False)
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

    prompt_rows = []
    for i, pr in enumerate(PROMPTS):
        prompt_rows.append({"prompt": pr, "greedy": gen(m, tok, pr, device, False), "sample_T0.8": gen(m, tok, pr, device, True, 417 + i)})

    cont_rows = []
    with (ROOT / "data/processed/text_v3/pretrain_val.jsonl").open("r", encoding="utf-8") as fh:
        for i, ln in enumerate(fh):
            if i >= 5:
                break
            words = json.loads(ln)["text"].split()
            prefix = " ".join(words[:45])
            cont_rows.append({"prefix": prefix, "greedy": gen(m, tok, prefix, device, False), "sample_T0.8": gen(m, tok, prefix, device, True, 700 + i)})

    out = ROOT / "runs/akm-paper-v2-stable01/step5k_generation_eval.json"
    out.write_text(json.dumps({"step": ck["global_step"], "best_val_loss": ck["best_val_loss"], "prompts": prompt_rows, "continuations": cont_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("STEP5K_GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
