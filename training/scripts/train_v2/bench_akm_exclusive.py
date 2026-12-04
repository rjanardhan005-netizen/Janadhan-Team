"""Exclusive GPU benchmark for 111.82M (6+6) and 211.06M (12+12) RoPE Encoder-Decoder AKM with BF16, SDPA, Fused AdamW, & Packing."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phytosim_v2.akm_encdec import (
    PaperEncoderDecoderAKM,
    dynamic_encdec_batches,
    pack_encdec_pretrain_pairs,
    verify_no_encdec_target_leakage,
)


def measure_variant(name: str, enc_l: int, dec_l: int, vocab: int = 16384, seq_cap: int = 256, token_budget: int = 1024) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    samples: list[int] = []
    stop = threading.Event()

    def poll():
        proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            while not stop.is_set():
                line = proc.stdout.readline() if proc.stdout else ""
                if not line:
                    break
                samples.append(int(line.strip()))
        finally:
            proc.terminate()
            proc.wait()

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    while not samples:
        time.sleep(0.05)

    try:
        model = PaperEncoderDecoderAKM(
            vocab_size=vocab, width=768, heads=12,
            encoder_layers=enc_l, decoder_layers=dec_l,
            ffn_mult=4, dropout=0.10, checkpoint_blocks=True,
        ).to(device)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5, fused=True)

        # Realistic synthetic packed agricultural token batches (zero leakage split)
        seqs = [torch.randint(4, vocab, (220,)).tolist() for _ in range(24)]
        pairs = pack_encdec_pretrain_pairs(seqs, bos_id=1, eos_id=2, max_src_len=seq_cap, max_tgt_len=seq_cap)
        batches = dynamic_encdec_batches(pairs, token_budget=token_budget)
        s0, m0, ti0, _ = [x.to(device) for x in batches[0]]
        verify_no_encdec_target_leakage(model, s0, m0, ti0)

        model.train()
        total_tok = 0
        # Warmup 1 step
        src, smask, tin, ty = [x.to(device) for x in batches[0]]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tin, src, smask)
            loss = F.cross_entropy(logits.flatten(0, 1), ty.flatten(), ignore_index=-100)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_s = len(samples)

        t0 = time.perf_counter()
        steps = min(5, len(batches))
        for b in batches[:steps]:
            src, smask, tin, ty = [x.to(device) for x in b]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(tin, src, smask)
                loss = F.cross_entropy(logits.flatten(0, 1), ty.flatten(), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_tok += int((ty != -100).sum())
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        board_peak = max(samples[start_s:]) if samples[start_s:] else samples[-1]
        return {
            "variant": name,
            "trainable_parameters": params,
            "status": "ok",
            "token_budget": token_budget,
            "optimizer_steps": steps,
            "tokens_processed": total_tok,
            "tokens_per_sec": round(total_tok / max(1e-6, dt), 1),
            "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "sampled_total_gpu_peak_mib": board_peak,
            "vram_headroom_6gb_mib": 6141 - board_peak,
        }
    except torch.cuda.OutOfMemoryError as exc:
        return {"variant": name, "status": "oom", "error": str(exc)[:120]}
    finally:
        stop.set()
        t.join(timeout=3)
        try:
            del model, opt
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    results = {
        "gpu": torch.cuda.get_device_name(0),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "benchmarks": [
            measure_variant("6_enc_6_dec_768_rope_budget1024", 6, 6, token_budget=1024),
            measure_variant("6_enc_6_dec_768_rope_budget2048", 6, 6, token_budget=2048),
            measure_variant("12_enc_12_dec_768_rope_budget512", 12, 12, token_budget=512),
        ],
    }
    out_p = ROOT / "runs/akm-paper-v2/exclusive_gpu_benchmark.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
