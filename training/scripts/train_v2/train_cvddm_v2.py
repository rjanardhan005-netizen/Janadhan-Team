"""Train PaperCVDDM + BayesianMCCE on complete 94,072-image, 108-class v3 snapshot (for DINO & local GPU)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phytosim_v2.augmentations import build_eval_transform, build_train_transform
from phytosim_v2.cvddm import build_cvddm
from phytosim_v2.losses import (
    CoralOrdinalLoss,
    FocalLoss,
    compute_classification_metrics,
    compute_ordinal_metrics,
)
from phytosim_v2.metrics_and_tracks import TRACK1_39_CLASSES, map_v3_severity_to_5stage


class VisionV3Dataset(Dataset):
    """Dataset wrapper reading immutable vision_v3 CSV or combined JSONL without copying source data."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        root_dir: Path,
        class_to_idx: dict[tuple[str, str], int],
        transform: Any,
    ) -> None:
        self.rows = rows
        self.root_dir = root_dir
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        r = self.rows[idx]
        img_path = self.root_dir / r["image"]
        with Image.open(img_path) as im:
            img = self.transform(im.convert("RGB"))
        label = self.class_to_idx[(r["crop"], r["disease"])]
        sev = map_v3_severity_to_5stage(r["crop"], r["disease"], r.get("severity"))
        return img, label, (-100 if sev is None else sev)


def load_rows_and_taxonomy(root: Path, snapshot_dir: Path | None = None) -> tuple[dict[str, list[dict[str, Any]]], list[tuple[str, str]], Path]:
    if snapshot_dir and (snapshot_dir / "vision.jsonl").exists():
        tax_raw = json.loads((snapshot_dir / "vision.taxonomy.json").read_text(encoding="utf-8"))
        classes = sorted((c, d) for c, ds in tax_raw.items() for d in ds)
        splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        with (snapshot_dir / "vision.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                splits[r["split"]].append(r)
        return splits, classes, snapshot_dir
    tax_raw = json.loads((root / "data/manifests/taxonomy.json").read_text(encoding="utf-8"))
    classes = sorted((c, d) for c, ds in tax_raw.items() for d in ds)
    splits = {}
    for s in ("train", "val", "test"):
        with (root / f"data/manifests/images_{s}.csv").open("r", encoding="utf-8-sig", newline="") as fh:
            splits[s] = list(csv.DictReader(fh))
    return splits, classes, root


def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    focal_fn: FocalLoss,
    ordinal_fn: CoralOrdinalLoss,
    track1_indices: list[int],
    amp: bool,
    dtype: torch.dtype,
) -> dict[str, Any]:
    model.eval()
    all_logits, all_labels, all_probs, all_sevs = [], [], [], []
    total_loss = 0.0
    total_n = 0
    with torch.inference_mode():
        for imgs, labels, sevs in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            sevs = sevs.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=amp):
                out = model(imgs)
                l_cls = focal_fn(out["disease_logits"], labels)
                valid = sevs >= 0
                l_sev = ordinal_fn(out["severity_cum_logits"][valid], sevs[valid]) if valid.any() else 0.0
                loss = l_cls + l_sev
            bs = labels.size(0)
            total_loss += float(loss) * bs
            total_n += bs
            all_logits.append(out["disease_logits"].cpu())
            all_labels.append(labels.cpu())
            all_probs.append(out["severity_probs"].cpu())
            all_sevs.append(sevs.cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    sev_probs = torch.cat(all_probs)
    sevs = torch.cat(all_sevs)
    valid = sevs >= 0

    track2_cls = compute_classification_metrics(logits, labels, class_subset=None)
    track1_cls = compute_classification_metrics(logits, labels, class_subset=track1_indices)
    sev_metrics = compute_ordinal_metrics(sev_probs[valid], sevs[valid]) if valid.any() else {}
    return {
        "loss": total_loss / max(1, total_n),
        "track2_108": track2_cls,
        "track1_39": track1_cls,
        "severity_5stage": sev_metrics,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/paper_v2.json")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, help="Optional snapshot dir containing vision.jsonl + images/")
    p.add_argument("--probe", type=Path, help="Optional probe_paper_v2.json overriding vision_batch & accumulation")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-epochs", type=int)
    p.add_argument("--max-steps", type=int, help="Optional cap for bounded smoke/benchmark")
    args = p.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    probe_file = args.probe or (args.work / "probe_paper_v2.json")
    if probe_file.exists():
        pr = json.loads(probe_file.read_text(encoding="utf-8"))
        sel = pr.get("selected") or {}
        if sel.get("vision_batch") and sel.get("accumulation"):
            cfg["vision_batch"] = int(sel["vision_batch"])
            cfg["accumulation"] = int(sel["accumulation"])
            print(f"Using probed config: vision_batch={cfg['vision_batch']}, accumulation={cfg['accumulation']}", flush=True)
    if cfg.get("tf32", True) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg["seed"])

    # Prefer local packaged ImageNet checkpoint if present
    b3_local = ROOT / "pretrained" / "efficientnet_b3_rwightman-b3899882.pth"
    if not b3_local.exists():
        b3_local = ROOT / "data/pretrained" / "efficientnet_b3_rwightman-b3899882.pth"
    if b3_local.exists() and cfg.get("cvddm_backbone") == "efficientnet_b3":
        cfg["cvddm_weights_path"] = str(b3_local)

    splits, classes, base_dir = load_rows_and_taxonomy(ROOT, args.snapshot)
    class_to_idx = {pair: i for i, pair in enumerate(classes)}
    track1_indices = [class_to_idx[pair] for pair in TRACK1_39_CLASSES if pair in class_to_idx]

    train_ds = VisionV3Dataset(splits["train"], base_dir, class_to_idx, build_train_transform(cfg["vision_size"]))
    val_ds = VisionV3Dataset(splits["val"], base_dir, class_to_idx, build_eval_transform(cfg["vision_size"]))
    test_ds = VisionV3Dataset(splits["test"], base_dir, class_to_idx, build_eval_transform(cfg["vision_size"]))

    nw = int(cfg.get("decode_threads", 2))
    bs = int(cfg.get("vision_batch", 16))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=nw, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=bs * 2, shuffle=False, num_workers=nw, pin_memory=torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_cvddm(len(classes), cfg).to(device)
    total_params = sum(t.numel() for t in model.parameters() if t.requires_grad)
    print(f"PaperCVDDM | device={device} | classes={len(classes)} (Track1={len(track1_indices)}) | params={total_params:,}", flush=True)

    # Effective-number focal alpha weights computed on TRAIN ONLY
    counts = Counter((r["crop"], r["disease"]) for r in splits["train"])
    beta = 0.999
    eff = [(1.0 - beta ** counts[c]) / (1.0 - beta) for c in classes]
    alpha = torch.tensor([1.0 / max(1e-6, e) for e in eff], dtype=torch.float32)
    alpha = alpha / alpha.mean()

    focal_fn = FocalLoss(gamma=float(cfg.get("focal_gamma", 2.0)), alpha=alpha).to(device)
    ordinal_fn = CoralOrdinalLoss(num_stages=5, mae_weight=float(cfg.get("ordinal_mae_weight", 0.25))).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg.get("weight_decay", 1e-5)),
        fused=True if (cfg.get("fused_adamw") and device.type == "cuda") else None,
    )
    amp = device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)

    args.work.mkdir(parents=True, exist_ok=True)
    start_ep, best_loss, stale = 0, float("inf"), 0
    history: list[dict[str, Any]] = []
    last_pt = args.work / "last.pt"
    best_pt = args.work / "best.pt"
    if args.resume and last_pt.exists():
        st = torch.load(last_pt, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        scaler.load_state_dict(st["scaler"])
        start_ep, best_loss, stale, history = st["epoch"] + 1, st["best_loss"], st["stale"], st["history"]
        print(f"Resumed from epoch {start_ep}", flush=True)

    epochs = int(args.max_epochs or cfg["epochs"])
    accum = int(cfg.get("accumulation", 2))
    grad_clip = float(cfg.get("grad_clip", 1.0))

    for ep in range(start_ep, epochs):
        if stale >= int(cfg.get("patience", 6)):
            break
        # Cosine LR decay matching Table-01
        lr_now = float(cfg["learning_rate"]) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs - 1))))
        for g in opt.param_groups:
            g["lr"] = lr_now

        model.train()
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        tr_loss, tr_n = 0.0, 0
        for step, (imgs, labels, sevs) in enumerate(train_loader):
            if args.max_steps and step >= args.max_steps:
                break
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            sevs = sevs.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=amp):
                out = model(imgs)
                l_cls = focal_fn(out["disease_logits"], labels)
                valid = sevs >= 0
                l_sev = ordinal_fn(out["severity_cum_logits"][valid], sevs[valid]) if valid.any() else 0.0
                loss = (l_cls + float(cfg.get("severity_loss_weight", 1.0)) * l_sev) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            bs_now = labels.size(0)
            tr_loss += float(loss.detach()) * accum * bs_now
            tr_n += bs_now
            if (step + 1) % 100 == 0:
                dt = time.perf_counter() - t0
                (args.work / "progress.json").write_text(json.dumps({
                    "epoch": ep + 1, "epochs": epochs, "step": step + 1, "steps": len(train_loader),
                    "loss": tr_loss / max(1, tr_n), "images_per_sec": tr_n / max(1e-6, dt),
                }), encoding="utf-8")

        val_m = evaluate_loader(model, val_loader, device, focal_fn, ordinal_fn, track1_indices, amp, dtype)
        dt = time.perf_counter() - t0
        improved = val_m["loss"] < best_loss
        stale = 0 if improved else stale + 1
        best_loss = min(best_loss, val_m["loss"])
        rec = {
            "epoch": ep,
            "lr": lr_now,
            "train_loss": tr_loss / max(1, tr_n),
            "train_images_per_sec": tr_n / max(1e-6, dt),
            "val": val_m,
            "trainable_parameters": total_params,
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)
        ckpt = {
            "epoch": ep, "best_loss": best_loss, "stale": stale, "history": history,
            "classes": classes, "track1_classes": list(TRACK1_39_CLASSES), "config": cfg,
            "model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
        }
        torch.save(ckpt, last_pt)
        if improved:
            torch.save(ckpt, best_pt)
        metrics_txt = "".join(json.dumps(r) + "\n" for r in history)
        (args.work / "metrics.jsonl").write_text(metrics_txt, encoding="utf-8")
        (args.work / "vision-run").mkdir(parents=True, exist_ok=True)
        (args.work / "vision-run" / "metrics.jsonl").write_text(metrics_txt, encoding="utf-8")
        (args.work / "status.json").write_text(json.dumps({
            "time": time.time(), "stage": "paper_cvddm_v2", "epoch": ep + 1, "epochs": epochs,
            "val_loss": val_m["loss"], "track2_acc": val_m["track2_108"]["accuracy"],
            "track1_acc": val_m["track1_39"]["accuracy"],
        }), encoding="utf-8")
        (args.work / "job-state.json").write_text(json.dumps({"stage": "paper_cvddm_v2", "state": "running", "epoch": ep + 1}), encoding="utf-8")

    # Final held-out two-track test evaluation on best.pt
    if best_pt.exists():
        best_st = torch.load(best_pt, map_location=device, weights_only=True)
        model.load_state_dict(best_st["model"])
    test_m = evaluate_loader(model, test_loader, device, focal_fn, ordinal_fn, track1_indices, amp, dtype)
    (args.work / "eval-test-two-track.json").write_text(json.dumps(test_m, indent=2), encoding="utf-8")
    (args.work / "vision-run").mkdir(parents=True, exist_ok=True)
    (args.work / "vision-run" / "eval-test.json").write_text(json.dumps(test_m, indent=2), encoding="utf-8")
    (args.work / "job-state.json").write_text(json.dumps({"stage": "paper_cvddm_v2", "state": "complete"}), encoding="utf-8")
    print("FINAL TEST:", json.dumps(test_m, indent=2), flush=True)


if __name__ == "__main__":
    main()
