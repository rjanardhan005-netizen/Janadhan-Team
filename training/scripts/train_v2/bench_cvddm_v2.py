"""Bounded RTX 3050 benchmark for PaperCVDDM keeping effective batch size = 32 across microbatches {4, 8, 16, 32}."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phytosim_v2.cvddm import build_cvddm
from phytosim_v2.losses import CoralOrdinalLoss, FocalLoss


@contextlib.contextmanager
def monitor_vram():
    samples: list[tuple[int, int]] = []
    stop = threading.Event()

    def poll():
        proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            while not stop.is_set():
                line = proc.stdout.readline() if proc.stdout else ""
                if not line:
                    break
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2:
                    samples.append((int(parts[0]), int(parts[1])))
        finally:
            proc.terminate()
            proc.wait()

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    while not samples:
        time.sleep(0.05)
    try:
        yield samples
    finally:
        stop.set()
        t.join(timeout=3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/paper_v2.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--classes", type=int, default=108)
    p.add_argument("--effective-batch", type=int, default=32)
    p.add_argument("--headroom-floor-mib", type=int, default=768)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for PaperCVDDM RTX 3050 benchmark")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    results = []

    for mb in (4, 8, 16, 32):
        accum = max(1, args.effective_batch // mb)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        local_cfg = dict(cfg, cvddm_pretrained=False)
        model = build_cvddm(args.classes, local_cfg).to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg.get("weight_decay", 1e-5)),
            fused=True if cfg.get("fused_adamw") else None,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
        focal = FocalLoss(gamma=float(cfg.get("focal_gamma", 2.0))).to(device)
        ordinal = CoralOrdinalLoss(num_stages=5, mae_weight=float(cfg.get("ordinal_mae_weight", 0.25))).to(device)

        x = torch.randn(mb, 3, cfg["vision_size"], cfg["vision_size"], device=device)
        y = torch.randint(0, args.classes, (mb,), device=device)
        s = torch.randint(0, 5, (mb,), device=device)

        with monitor_vram() as samples:
            free_now = samples[0][1] - samples[0][0]
            prev_res = results[-1]["cuda_peak_reserved_mib"] if results else 0.0
            if free_now < args.headroom_floor_mib + prev_res * 0.5:
                break
            try:
                # Warmup 1 optimizer step (accum microbatches)
                for _ in range(accum):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=amp_dtype):
                        out = model(x)
                        loss = (focal(out["disease_logits"], y) + ordinal(out["severity_cum_logits"], s)) / accum
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start_idx = len(samples)

                t0 = time.perf_counter()
                steps = 2
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    for _ in range(accum):
                        with torch.autocast("cuda", dtype=amp_dtype):
                            out = model(x)
                            loss = (focal(out["disease_logits"], y) + ordinal(out["severity_cum_logits"], s)) / accum
                        scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                peak_board = max(u for u, _ in samples[start_idx:]) if samples[start_idx:] else samples[-1][0]
                total_board = samples[-1][1]
                headroom = total_board - peak_board
                row = {
                    "vision_batch": mb,
                    "accumulation": accum,
                    "effective_batch": mb * accum,
                    "images": steps * accum * mb,
                    "images_per_sec": round((steps * accum * mb) / max(1e-6, dt), 2),
                    "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                    "sampled_board_peak_mib": peak_board,
                    "board_total_mib": total_board,
                    "headroom_mib": headroom,
                }
                if headroom >= args.headroom_floor_mib:
                    results.append(row)
                else:
                    row["rejected_reason"] = f"headroom {headroom} < {args.headroom_floor_mib} MiB"
                    results.append(row)
                    break
            except torch.cuda.OutOfMemoryError:
                results.append({"vision_batch": mb, "accumulation": accum, "oom": True})
                break
        del model, opt, x, y, s

    eligible = [r for r in results if not r.get("oom") and not r.get("rejected_reason")]
    if not eligible:
        raise RuntimeError(f"No microbatch satisfied headroom floor >= {args.headroom_floor_mib} MiB: {results}")
    best = max(eligible, key=lambda r: r["images_per_sec"])
    out_obj = {
        "gpu": torch.cuda.get_device_name(0),
        "effective_batch": args.effective_batch,
        "candidates": results,
        "selected": best,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(json.dumps(out_obj, indent=2), flush=True)


if __name__ == "__main__":
    main()
