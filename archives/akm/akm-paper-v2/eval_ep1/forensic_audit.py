import gc
import json
import math
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path

import torch
torch.set_num_threads(2)

OUT_DIR = Path("runs/akm-paper-v2/eval_ep1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Analyze metrics_steps.jsonl
rows = []
with open("runs/akm-paper-v2/metrics_steps.jsonl", "r", encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            rows.append(json.loads(line))

losses = [r["train_loss"] for r in rows]
gns = [r["grad_norm"] for r in rows]
min_loss_r = min(rows, key=lambda r: r["train_loss"])
max_loss_r = max(rows, key=lambda r: r["train_loss"])
max_gn_r = max(rows, key=lambda r: r["grad_norm"])

spikes = {}
for th in (5.0, 20.0, 100.0, 1e4, 1e6, 1e9):
    spikes[f">{th:.0e}"] = next((r for r in rows if r["grad_norm"] > th), None)

buckets = []
step_sz = max(1, len(rows) // 20)
for i in range(0, len(rows), step_sz):
    chunk = rows[i : i + step_sz]
    buckets.append({
        "step_start": chunk[0]["step"],
        "step_end": chunk[-1]["step"],
        "epoch": chunk[0]["epoch"],
        "shard": chunk[-1]["shard"],
        "mean_loss": round(sum(x["train_loss"] for x in chunk) / len(chunk), 4),
        "min_loss": round(min(x["train_loss"] for x in chunk), 4),
        "max_loss": round(max(x["train_loss"] for x in chunk), 4),
        "median_gn": round(sorted(x["grad_norm"] for x in chunk)[len(chunk) // 2], 4),
        "max_gn": round(max(x["grad_norm"] for x in chunk), 4),
        "lr": chunk[-1]["lr"],
    })

# Check around min_loss -> jump
min_idx = rows.index(min_loss_r)
around_spike = []
first_100 = spikes[">1e+02"]
if first_100:
    si = rows.index(first_100)
    around_spike = rows[max(0, si - 5) : min(len(rows), si + 10)]

# 2. Inspect best.pt checkpoint on CPU & export weights-only
ckpt_path = Path("runs/akm-paper-v2/best.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
sd = ckpt["model"]

nan_tensors = []
inf_tensors = []
param_count = 0
layer_stats = []

for name, t in sd.items():
    param_count += t.numel()
    tf = t.float()
    n_nan = int(torch.isnan(tf).sum().item())
    n_inf = int(torch.isinf(tf).sum().item())
    if n_nan:
        nan_tensors.append((name, n_nan))
    if n_inf:
        inf_tensors.append((name, n_inf))
    if name in (
        "tokens.weight",
        "enc_norm.weight",
        "dec_norm.weight",
        "encoder.0.self_attn.q_proj.weight",
        "encoder.5.ffn.0.weight",
        "decoder.0.self_attn.q_proj.weight",
        "decoder.0.cross_attn.q_proj.weight",
        "decoder.5.ffn.3.weight",
    ):
        layer_stats.append({
            "name": name,
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "mean": round(float(tf.mean().item()), 6),
            "std": round(float(tf.std().item()), 6),
            "min": round(float(tf.min().item()), 6),
            "max": round(float(tf.max().item()), 6),
            "abs_max": round(float(tf.abs().max().item()), 6),
        })

weights_only_path = OUT_DIR / "model_ep1_weights_only.pt"
torch.save({
    "model": sd,
    "config": ckpt.get("config"),
    "epoch": ckpt.get("epoch"),
    "global_step": ckpt.get("global_step"),
    "total_tokens_done": ckpt.get("total_tokens_done"),
    "best_val_loss": ckpt.get("best_val_loss"),
}, weights_only_path)

ckpt_meta = {
    "checkpoint_path": str(ckpt_path),
    "checkpoint_mib": round(ckpt_path.stat().st_size / (1024 ** 2), 2),
    "weights_only_path": str(weights_only_path),
    "weights_only_mib": round(weights_only_path.stat().st_size / (1024 ** 2), 2),
    "keys": list(ckpt.keys()),
    "epoch": ckpt.get("epoch"),
    "global_step": ckpt.get("global_step"),
    "total_tokens_done": ckpt.get("total_tokens_done"),
    "best_val_loss": ckpt.get("best_val_loss"),
    "elapsed_seconds": ckpt.get("elapsed_seconds"),
    "config": ckpt.get("config"),
    "param_count": param_count,
    "nan_tensors": nan_tensors,
    "inf_tensors": inf_tensors,
    "layer_stats": layer_stats,
}
del ckpt, sd
gc.collect()

report = {
    "total_logged_steps": len(rows),
    "first_step": rows[0],
    "last_step": rows[-1],
    "min_train_loss": min_loss_r,
    "max_train_loss": max_loss_r,
    "max_grad_norm": max_gn_r,
    "grad_norm_thresholds": spikes,
    "around_first_gn_100": around_spike,
    "trajectory_buckets": buckets,
    "checkpoint_inspection": ckpt_meta,
}
(OUT_DIR / "forensic_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("FORENSIC_DONE", "params=", param_count, "nans=", len(nan_tensors), "infs=", len(inf_tensors), "min_loss=", min_loss_r["train_loss"], "at step", min_loss_r["step"])
