"""Sequential 8-baseline vision trainer & evaluator for DINO RTX 3050 (reusing vision_v3 & PaperCVDDM metrics)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw
from rich.console import Console
from rich.live import Live
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from akm_dashboard import HardwareMonitor, write_atomic_json  # noqa: E402
from baseline_dashboard import BaselineDashboardRenderer  # noqa: E402
from baseline_registry import PAPER_BASELINES_8, build_baseline_model  # noqa: E402
from phytosim_v2.augmentations import build_eval_transform, build_train_transform  # noqa: E402
from phytosim_v2.losses import compute_classification_metrics  # noqa: E402
from phytosim_v2.metrics_and_tracks import TRACK1_39_CLASSES  # noqa: E402
from train_cvddm_v2 import VisionV3Dataset, load_rows_and_taxonomy  # noqa: E402


def _acquire_lock(lock_path: Path) -> None:
    if lock_path.exists():
        try:
            old_pid = int(lock_path.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid() and psutil.pid_exists(old_pid):
                raise RuntimeError(
                    f"Baseline training already active under PID {old_pid}. "
                    f"Use read-only monitor:\n"
                    f"  .\\.venv\\Scripts\\python.exe scripts/train_v2/baseline_dashboard.py --work {lock_path.parent}"
                )
        except ValueError:
            pass
    lock_path.write_text(str(os.getpid()), encoding="utf-8")


def _release_lock(lock_path: Path) -> None:
    try:
        if lock_path.exists() and lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock_path.unlink(missing_ok=True)
    except Exception:
        pass


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def probe_safe_batch(
    key: str,
    num_classes: int,
    pretrained_dir: Path | None,
    device: torch.device,
    amp: bool,
    dtype: torch.dtype,
    out_path: Path,
    effective_batch: int = 32,
) -> dict[str, Any]:
    """Benchmark safe microbatch (micro * accum == 32) independently for each baseline on 6GB RTX 3050."""
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    if device.type != "cuda":
        res = {"model": key, "selected": {"micro_batch": 8, "accumulation": 4, "img_per_sec": None, "peak_vram_mib": 0.0}}
        write_atomic_json(out_path, res)
        return res

    total_vram_mib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
    safe_limit_mib = total_vram_mib * 0.85
    candidates = [(32, 1), (16, 2), (8, 4), (4, 8), (2, 16)]
    measured = []
    selected = None

    for bs, accum in candidates:
        if bs * accum != effective_batch:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            _, model = build_baseline_model(key, num_classes, pretrained_dir=pretrained_dir, pretrained=False)
            model = model.to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
            x = torch.randn(bs, 3, 224, 224, device=device)
            y = torch.randint(0, num_classes, (bs,), device=device)

            for step in range(4):
                if step == 1:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=dtype, enabled=amp):
                    loss = F.cross_entropy(model(x), y) / accum
                scaler.scale(loss).backward()
                if (step + 1) % accum == 0 or step == 3:
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = max(1e-6, time.perf_counter() - t0)
            peak_mib = torch.cuda.max_memory_reserved() / (1024 ** 2)
            ips = (3 * bs) / dt
            entry = {
                "micro_batch": bs,
                "accumulation": accum,
                "img_per_sec": round(ips, 2),
                "peak_vram_mib": round(peak_mib, 1),
                "safe": peak_mib <= safe_limit_mib,
            }
            measured.append(entry)
            del model, opt, scaler, x, y
            if entry["safe"] and (selected is None or entry["img_per_sec"] > selected["img_per_sec"]):
                selected = entry
        except torch.cuda.OutOfMemoryError:
            measured.append({"micro_batch": bs, "accumulation": accum, "status": "oom"})
            gc.collect()
            torch.cuda.empty_cache()

    if selected is None:
        selected = {"micro_batch": 2, "accumulation": 16, "img_per_sec": 0.0, "peak_vram_mib": safe_limit_mib, "fallback": True}

    payload = {"model": key, "device": torch.cuda.get_device_name(device), "candidates": measured, "selected": selected}
    write_atomic_json(out_path, payload)
    return payload


@torch.inference_mode()
def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    track1_indices: list[int],
    amp: bool,
    dtype: torch.dtype,
    max_batches: int | None = None,
) -> dict[str, Any]:
    model.eval()
    all_logits, all_labels = [], []
    tot_loss, tot_n = 0.0, 0
    for idx, (imgs, labels, _) in enumerate(loader):
        if max_batches and idx >= max_batches:
            break
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            logits = model(imgs)
            loss = F.cross_entropy(logits, labels, reduction="sum")
        tot_loss += float(loss.item())
        tot_n += int(labels.size(0))
        all_logits.append(logits.float().cpu())
        all_labels.append(labels.cpu())
    logits_cat = torch.cat(all_logits)
    labels_cat = torch.cat(all_labels)
    t2 = compute_classification_metrics(logits_cat, labels_cat, class_subset=None)
    t1 = compute_classification_metrics(logits_cat, labels_cat, class_subset=track1_indices)
    return {
        "loss": tot_loss / max(1, tot_n),
        "track2_108": t2,
        "track1_39": t1,
        "logits": logits_cat,
        "labels": labels_cat,
    }


@torch.inference_mode()
def measure_latency_ms(
    model: torch.nn.Module,
    device: torch.device,
    amp: bool,
    dtype: torch.dtype,
    iters: int = 80,
) -> float:
    model.eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(15):
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round(1000.0 * (time.perf_counter() - t0) / iters, 3)


def save_confusion_artifacts(
    logits: torch.Tensor,
    labels: torch.Tensor,
    classes: list[tuple[str, str]],
    out_csv: Path,
    out_png: Path,
) -> None:
    k = len(classes)
    preds = logits.argmax(dim=-1).numpy()
    targs = labels.numpy()
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(targs, preds):
        cm[int(t), int(p)] += 1

    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        names = [f"{c}__{d}" for c, d in classes]
        w.writerow(["true\\pred", *names])
        for i, nm in enumerate(names):
            w.writerow([nm, *cm[i].tolist()])

    # Normalized row heatmap rendered cleanly via PIL (zero matplotlib backend dependency issues)
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    norm = cm / row_sums
    scale = max(2, 432 // max(1, k))
    sz = k * scale
    img = Image.new("RGB", (sz, sz), (15, 18, 25))
    px = img.load()
    for i in range(k):
        for j in range(k):
            v = float(norm[i, j])
            if v <= 0:
                col = (18, 22, 30)
            else:
                r = int(30 + 225 * v)
                g = int(120 + 135 * v) if i == j else int(40 + 80 * v)
                b = int(200 * (1.0 - 0.5 * v))
                col = (min(255, r), min(255, g), min(255, b))
            for dy in range(scale):
                for dx in range(scale):
                    px[j * scale + dx, i * scale + dy] = col
    img.save(out_png)


def save_learning_curves(history: list[dict[str, Any]], title: str, out_png: Path) -> None:
    w, h = 760, 380
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 10), f"{title} Learning Curves", fill=(0, 0, 0))
    if not history:
        img.save(out_png)
        return
    max_loss = max([r["train_loss"] for r in history] + [r["val_loss"] for r in history] + [1.0])
    n = len(history)
    def xy(idx: int, val: float, ymax: float) -> tuple[int, int]:
        x = 50 + int(idx * 670 / max(1, n - 1))
        y = 330 - int(270 * min(1.0, max(0.0, val / max(1e-6, ymax))))
        return x, y
    tr_pts = [xy(i, r["train_loss"], max_loss) for i, r in enumerate(history)]
    va_pts = [xy(i, r["val_loss"], max_loss) for i, r in enumerate(history)]
    f1_pts = [xy(i, r["val_f1_108"], 1.0) for i, r in enumerate(history)]
    if n > 1:
        draw.line(tr_pts, fill=(30, 80, 190), width=3)
        draw.line(va_pts, fill=(190, 70, 30), width=3)
        draw.line(f1_pts, fill=(30, 150, 70), width=3)
    draw.text((50, 350), "Blue=TrainLoss | Red=ValLoss | Green=ValMacroF1", fill=(40, 40, 40))
    img.save(out_png)


def generate_comparison_reports(work_dir: Path, epochs_budget: int) -> None:
    """Write CSV, JSON, Markdown, and PNG comparison reports from all completed done.json receipts."""
    rows: list[dict[str, Any]] = []
    for spec in PAPER_BASELINES_8:
        dp = work_dir / spec.key / "done.json"
        if dp.exists():
            rows.append(json.loads(dp.read_text(encoding="utf-8")))
    # Also include any non-8 model if explicitly run
    for dp in sorted(work_dir.glob("*/done.json")):
        d = json.loads(dp.read_text(encoding="utf-8"))
        if not any(r["model_key"] == d["model_key"] for r in rows):
            rows.append(d)

    rep_dir = work_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    regime = (
        f"Preliminary {epochs_budget}-Epoch Comparison"
        if epochs_budget <= 10
        else f"Extended {epochs_budget}-Epoch Comparison"
    )

    write_atomic_json(
        rep_dir / "baseline_comparison.json",
        {"regime": regime, "epochs_budget": epochs_budget, "models_completed": len(rows), "results": rows},
    )

    csv_path = rep_dir / "baseline_comparison.csv"
    fields = [
        "model_key", "paper_name", "epochs_trained", "params_m", "micro_batch", "accumulation",
        "t1_39_acc_pct", "t1_39_macro_f1_pct", "t2_108_acc_pct", "t2_108_macro_prec_pct",
        "t2_108_macro_rec_pct", "t2_108_macro_f1_pct", "latency_ms", "peak_gpu_mib", "duration_s",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})

    md_lines = [
        f"# PhytoSim AI — Vision Baseline Comparison ({regime})",
        "",
        f"> **Evaluation Regime:** {regime} (`effective_batch=32`, `AdamW lr=1e-4, wd=1e-5`, ImageNet pretrained, `224x224`, held-out `test` split `n=12,940`).",
        "> Preliminary 5-epoch benchmarks reflect early convergence rates and must not be equated with converged 100-epoch PaperCVDDM results.",
        "",
        "| Model | Params (M) | Epochs | Track-1 (39) Acc | Track-1 F1 | Track-2 (108) Acc | Track-2 Prec | Track-2 Rec | Track-2 F1 | Latency (ms) | Peak VRAM (MiB) | Time (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['paper_name']} | {r['params_m']:.2f} | {r['epochs_trained']} | "
            f"{r['t1_39_acc_pct']:.2f}% | {r['t1_39_macro_f1_pct']:.2f}% | "
            f"{r['t2_108_acc_pct']:.2f}% | {r['t2_108_macro_prec_pct']:.2f}% | "
            f"{r['t2_108_macro_rec_pct']:.2f}% | {r['t2_108_macro_f1_pct']:.2f}% | "
            f"{r['latency_ms']:.2f} | {r['peak_gpu_mib']:.0f} | {r['duration_s']:.1f} |"
        )
    (rep_dir / "baseline_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Summary bar chart PNG
    img = Image.new("RGB", (820, 420), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 12), f"DINO Vision Baselines ({regime}) - Track 2 (108-Class) Accuracy & Macro-F1", fill=(0, 0, 0))
    if rows:
        bw = max(24, min(65, 680 // max(1, len(rows))))
        gap = max(12, (740 - bw * len(rows)) // max(1, len(rows) + 1))
        for idx, r in enumerate(rows):
            x0 = 40 + gap + idx * (bw + gap)
            acc_h = int(280 * min(100.0, float(r["t2_108_acc_pct"])) / 100.0)
            f1_h = int(280 * min(100.0, float(r["t2_108_macro_f1_pct"])) / 100.0)
            draw.rectangle([x0, 350 - acc_h, x0 + bw // 2 - 2, 350], fill=(35, 110, 200))
            draw.rectangle([x0 + bw // 2 + 2, 350 - f1_h, x0 + bw, 350], fill=(35, 160, 85))
            draw.text((x0, 358), r["paper_name"][:10], fill=(0, 0, 0))
            draw.text((x0, 336 - acc_h), f"{r['t2_108_acc_pct']:.1f}", fill=(20, 60, 140))
    draw.text((40, 392), "Blue = Track-2 Accuracy (%) | Green = Track-2 Macro-F1 (%)", fill=(50, 50, 50))
    img.save(rep_dir / "baseline_comparison.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("runs/DINO/baselines"))
    p.add_argument("--snapshot", type=Path, help="Path to PhytoSim-PaperCVDDM-01/snapshot")
    p.add_argument("--pretrained-dir", type=Path, help="Folder containing offline ImageNet .pth files")
    p.add_argument("--models", nargs="+", default=[s.key for s in PAPER_BASELINES_8])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--save-every-steps", type=int, default=250)
    p.add_argument("--decode-threads", type=int, default=2)
    p.add_argument("--max-steps", type=int, help="Optional step cap per model for bounded verification")
    p.add_argument("--max-val-batches", type=int, help="Optional val batch cap for bounded verification")
    p.add_argument("--no-pretrained", action="store_true", help="Only for synthetic CPU unit verification")
    p.add_argument("--no-dashboard", action="store_true")
    args = p.parse_args()

    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    lock_path = work / "train.lock"
    _acquire_lock(lock_path)

    hw = HardwareMonitor(work_dir=work, interval=1.5)
    hw.start()
    use_dash = not args.no_dashboard
    console = Console() if use_dash else None
    renderer = BaselineDashboardRenderer(work_dir=work) if use_dash else None

    events_path = work / "events.jsonl"
    state_path = work / "telemetry_state.json"
    events_buf: deque[str] = deque(maxlen=12)

    def log_event(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        events_buf.append(f"[{ts}] {msg}")
        _append_jsonl(events_path, {"time": ts, "msg": msg})

    if args.snapshot is None:
        dino_snap = Path(r"C:\PhytoSim_Worker\PhytoSim-PaperCVDDM-01\snapshot")
        args.snapshot = dino_snap if (dino_snap / "vision.jsonl").exists() else None
    if args.pretrained_dir is None:
        args.pretrained_dir = ROOT / "pretrained" if (ROOT / "pretrained").exists() else ROOT / "data/pretrained"

    splits, classes, base_dir = load_rows_and_taxonomy(ROOT, args.snapshot)
    class_to_idx = {pair: i for i, pair in enumerate(classes)}
    track1_indices = [class_to_idx[pair] for pair in TRACK1_39_CLASSES if pair in class_to_idx]

    train_ds = VisionV3Dataset(splits["train"], base_dir, class_to_idx, build_train_transform(224))
    val_ds = VisionV3Dataset(splits["val"], base_dir, class_to_idx, build_eval_transform(224))
    test_ds = VisionV3Dataset(splits["test"], base_dir, class_to_idx, build_eval_transform(224))

    state: dict[str, Any] = {
        "status": "RUNNING",
        "pid": os.getpid(),
        "models_completed": 0,
        "models_total": len(args.models),
        "current_model": "N/A",
        "current_model_key": None,
        "param_count": None,
        "queue_summary": f"{len(args.models)} baselines",
        "epoch": 0,
        "max_epochs": args.epochs,
        "budget_label": f"{args.epochs}ep",
        "batch_idx": 0,
        "total_batches": 0,
        "images_processed": 0,
        "img_per_sec": None,
        "micro_batch": None,
        "accumulation": None,
        "effective_batch": 32,
        "model_elapsed_s": 0.0,
        "model_eta_s": None,
        "queue_eta_s": None,
        "train_loss": None,
        "val_loss": None,
        "val_acc_pct": None,
        "best_val_acc_pct": None,
        "val_prec_pct": None,
        "val_rec_pct": None,
        "val_f1_pct": None,
        "best_val_f1_pct": None,
        "lr": args.lr,
        "patience_used": 0,
        "max_patience": args.patience,
        "latest_ckpt": "N/A",
        "best_ckpt": "N/A",
        "last_save_time": "N/A",
        "resume_status": "Fresh",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    last_ui_ts = 0.0
    live_ctx: Live | None = None
    loss_hist: deque[float] = deque(maxlen=40)

    def publish(force: bool = False) -> None:
        nonlocal last_ui_ts
        now = time.perf_counter()
        if not force and (now - last_ui_ts) < 1.2:
            return
        last_ui_ts = now
        state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_atomic_json(state_path, state)
        if live_ctx is not None and renderer is not None:
            live_ctx.update(renderer.build_renderable(state, hw.snapshot(), list(events_buf), list(loss_hist)))

    stop_requested = False

    def _on_sig(_s, _f) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    completed_durations: list[float] = []
    try:
        if use_dash and console is not None:
            live_ctx = Live(console=console, refresh_per_second=1.0, screen=True)
            live_ctx.__enter__()

        for q_idx, m_key in enumerate(args.models):
            if stop_requested:
                break
            mdir = work / m_key
            mdir.mkdir(parents=True, exist_ok=True)
            done_file = mdir / "done.json"
            if done_file.exists():
                d_prev = json.loads(done_file.read_text(encoding="utf-8"))
                completed_durations.append(float(d_prev.get("duration_s", 0.0)))
                state["models_completed"] = q_idx + 1
                log_event(f"Skipped completed baseline: {m_key}")
                publish(force=True)
                continue

            state["current_model_key"] = m_key
            state["status"] = "BENCHMARKING"
            state["epoch"] = 0
            state["images_processed"] = 0
            loss_hist.clear()
            publish(force=True)

            probe = probe_safe_batch(
                m_key, len(classes), args.pretrained_dir, device, amp, dtype, mdir / f"probe_{m_key}.json"
            )
            micro_bs = int(probe["selected"]["micro_batch"])
            accum = int(probe["selected"]["accumulation"])
            state["micro_batch"] = micro_bs
            state["accumulation"] = accum

            spec, model = build_baseline_model(
                m_key, len(classes), pretrained_dir=args.pretrained_dir, pretrained=not args.no_pretrained
            )
            model = model.to(device)
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            state["current_model"] = spec.paper_name
            state["param_count"] = params
            log_event(f"Starting {spec.paper_name} ({params:,} params, bs={micro_bs}x{accum}=32)")

            nw = args.decode_threads
            pin = device.type == "cuda"
            train_loader = DataLoader(train_ds, batch_size=micro_bs, shuffle=True, num_workers=nw, pin_memory=pin)
            val_loader = DataLoader(val_ds, batch_size=micro_bs * 2, shuffle=False, num_workers=nw, pin_memory=pin)
            test_loader = DataLoader(test_ds, batch_size=micro_bs * 2, shuffle=False, num_workers=nw, pin_memory=pin)

            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)

            last_pt = mdir / "last.pt"
            best_pt = mdir / "best.pt"
            start_ep, best_f1, best_acc, stale = 0, -1.0, 0.0, 0
            history: list[dict[str, Any]] = []
            prior_s = 0.0

            if last_pt.exists():
                ck = torch.load(last_pt, map_location="cpu", weights_only=False)
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["optimizer"])
                scaler.load_state_dict(ck["scaler"])
                start_ep = int(ck["epoch"]) + 1
                best_f1 = float(ck.get("best_f1", -1.0))
                best_acc = float(ck.get("best_acc", 0.0))
                stale = int(ck.get("stale", 0))
                history = ck.get("history", [])
                prior_s = float(ck.get("duration_s", 0.0))
                state["resume_status"] = f"Resumed {m_key} @ ep {start_ep}"
                log_event(f"Resumed {spec.paper_name} from epoch {start_ep}")
            else:
                state["resume_status"] = f"Fresh ({m_key})"

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t_model0 = time.perf_counter()
            state["status"] = "RUNNING"
            state["total_batches"] = min(args.max_steps, len(train_loader)) if args.max_steps else len(train_loader)
            state["best_val_f1_pct"] = (best_f1 * 100.0) if best_f1 >= 0 else None
            state["best_val_acc_pct"] = (best_acc * 100.0) if best_f1 >= 0 else None

            def save_ckpt(path: Path, ep_done: int) -> None:
                tmp = path.with_suffix(".tmp")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": ep_done,
                        "best_f1": best_f1,
                        "best_acc": best_acc,
                        "stale": stale,
                        "history": history,
                        "duration_s": prior_s + (time.perf_counter() - t_model0),
                    },
                    tmp,
                )
                tmp.replace(path)
                state["last_save_time"] = time.strftime("%H:%M:%S")
                if path == last_pt:
                    state["latest_ckpt"] = f"{m_key}/last.pt"
                else:
                    state["best_ckpt"] = f"{m_key}/best.pt"

            for ep in range(start_ep, args.epochs):
                if stop_requested or stale >= args.patience:
                    break
                state["epoch"] = ep + 1
                lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, args.epochs - 1))))
                for g in opt.param_groups:
                    g["lr"] = lr_now
                state["lr"] = lr_now

                model.train()
                opt.zero_grad(set_to_none=True)
                tr_loss_sum, tr_n = 0.0, 0
                t_ep0 = time.perf_counter()

                for b_idx, (imgs, labels, _) in enumerate(train_loader):
                    if stop_requested or (args.max_steps and b_idx >= args.max_steps):
                        break
                    imgs = imgs.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    with torch.autocast(device.type, dtype=dtype, enabled=amp):
                        logits = model(imgs)
                        loss = F.cross_entropy(logits, labels) / accum
                    scaler.scale(loss).backward()
                    if (b_idx + 1) % accum == 0 or (b_idx + 1) == len(train_loader) or (args.max_steps and b_idx + 1 == args.max_steps):
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)

                    bs_now = int(labels.size(0))
                    step_l = float(loss.detach().item()) * accum
                    tr_loss_sum += step_l * bs_now
                    tr_n += bs_now
                    loss_hist.append(step_l)

                    el_ep = max(1e-6, time.perf_counter() - t_ep0)
                    ips = tr_n / el_ep
                    el_mod = prior_s + (time.perf_counter() - t_model0)
                    rem_b = max(0, state["total_batches"] - (b_idx + 1))
                    rem_ep_s = (rem_b * micro_bs / ips) if ips > 0 else 0.0
                    rem_mod_s = rem_ep_s + max(0, args.epochs - (ep + 1)) * (el_ep / max(1e-3, (b_idx + 1) / max(1, state["total_batches"])))
                    rem_models = max(0, len(args.models) - (q_idx + 1))
                    avg_mod_dur = (sum(completed_durations) / len(completed_durations)) if completed_durations else (el_mod + rem_mod_s)
                    state["batch_idx"] = b_idx + 1
                    state["images_processed"] = tr_n
                    state["img_per_sec"] = ips
                    state["train_loss"] = step_l
                    state["model_elapsed_s"] = el_mod
                    state["model_eta_s"] = rem_mod_s
                    state["queue_eta_s"] = rem_mod_s + rem_models * avg_mod_dur
                    _append_jsonl(mdir / "steps.jsonl", {"ep": ep, "batch": b_idx + 1, "loss": round(step_l, 4)})
                    if (b_idx + 1) % args.save_every_steps == 0:
                        save_ckpt(last_pt, ep - 1)
                    publish(force=False)

                if stop_requested:
                    save_ckpt(last_pt, ep - 1)
                    state["status"] = "INTERRUPTED"
                    log_event(f"Interrupted during {spec.paper_name} ep {ep + 1}; saved last.pt")
                    publish(force=True)
                    break

                # Validation
                state["status"] = "EVALUATING"
                publish(force=True)
                val_res = evaluate_split(model, val_loader, device, track1_indices, amp, dtype, max_batches=args.max_val_batches)
                v_loss = val_res["loss"]
                t2_v = val_res["track2_108"]
                v_acc = float(t2_v["accuracy"] or 0.0)
                v_f1 = float(t2_v["macro_f1"] or 0.0)
                v_prec = float(t2_v["macro_precision"] or 0.0)
                v_rec = float(t2_v["macro_recall"] or 0.0)

                state["val_loss"] = v_loss
                state["val_acc_pct"] = v_acc * 100.0
                state["val_prec_pct"] = v_prec * 100.0
                state["val_rec_pct"] = v_rec * 100.0
                state["val_f1_pct"] = v_f1 * 100.0

                if v_f1 > best_f1:
                    best_f1 = v_f1
                    best_acc = v_acc
                    stale = 0
                    save_ckpt(best_pt, ep)
                    state["best_val_f1_pct"] = best_f1 * 100.0
                    state["best_val_acc_pct"] = best_acc * 100.0
                    log_event(f"{spec.paper_name} ep {ep+1} NEW BEST val_F1={best_f1*100:.2f}% val_Acc={best_acc*100:.2f}%")
                else:
                    stale += 1
                state["patience_used"] = stale

                history.append({
                    "epoch": ep + 1,
                    "train_loss": tr_loss_sum / max(1, tr_n),
                    "val_loss": v_loss,
                    "val_acc_108": v_acc,
                    "val_f1_108": v_f1,
                })
                save_ckpt(last_pt, ep)
                _append_jsonl(mdir / "epochs.jsonl", history[-1])
                state["status"] = "RUNNING"
                publish(force=True)

            if stop_requested:
                break

            # Held-out Test Evaluation on Best Checkpoint (never selected on test!)
            state["status"] = "EVALUATING"
            publish(force=True)
            if best_pt.exists():
                ck_b = torch.load(best_pt, map_location="cpu", weights_only=False)
                model.load_state_dict(ck_b["model"])
            test_res = evaluate_split(model, test_loader, device, track1_indices, amp, dtype, max_batches=args.max_val_batches)
            lat_ms = measure_latency_ms(model, device, amp, dtype)
            peak_mib = (torch.cuda.max_memory_reserved() / (1024 ** 2)) if device.type == "cuda" else 0.0
            dur_s = prior_s + (time.perf_counter() - t_model0)
            completed_durations.append(dur_s)

            save_confusion_artifacts(
                test_res["logits"], test_res["labels"], classes, mdir / "confusion_108.csv", mdir / "confusion_108.png"
            )
            save_learning_curves(history, spec.paper_name, mdir / "learning_curves.png")

            t1 = test_res["track1_39"]
            t2 = test_res["track2_108"]
            done_payload = {
                "model_key": m_key,
                "paper_name": spec.paper_name,
                "epochs_trained": len(history),
                "params_m": round(params / 1e6, 3),
                "trainable_parameters": params,
                "micro_batch": micro_bs,
                "accumulation": accum,
                "t1_39_acc_pct": round(float(t1["accuracy"] or 0.0) * 100.0, 3),
                "t1_39_macro_f1_pct": round(float(t1["macro_f1"] or 0.0) * 100.0, 3),
                "t2_108_acc_pct": round(float(t2["accuracy"] or 0.0) * 100.0, 3),
                "t2_108_macro_prec_pct": round(float(t2["macro_precision"] or 0.0) * 100.0, 3),
                "t2_108_macro_rec_pct": round(float(t2["macro_recall"] or 0.0) * 100.0, 3),
                "t2_108_macro_f1_pct": round(float(t2["macro_f1"] or 0.0) * 100.0, 3),
                "latency_ms": lat_ms,
                "peak_gpu_mib": round(peak_mib, 1),
                "duration_s": round(dur_s, 1),
            }
            write_atomic_json(done_file, done_payload)
            generate_comparison_reports(work, args.epochs)
            state["models_completed"] = q_idx + 1
            log_event(
                f"DONE {spec.paper_name}: T2_Acc={done_payload['t2_108_acc_pct']:.2f}% "
                f"T2_F1={done_payload['t2_108_macro_f1_pct']:.2f}% lat={lat_ms:.1f}ms"
            )
            publish(force=True)

            del model, opt, scaler
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if not stop_requested:
            state["status"] = "COMPLETED"
            publish(force=True)
            if not use_dash:
                print(f"BASELINES_COMPLETED: {state['models_completed']}/{len(args.models)}", flush=True)
    finally:
        if live_ctx is not None:
            live_ctx.__exit__(None, None, None)
        hw.stop()
        _release_lock(lock_path)


if __name__ == "__main__":
    main()
