"""Stabilized AKM v2 (QK-Norm + FP32 softmax + residual init + spike skip) isolated trainer for runs/akm-paper-v2-stable01."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.live import Live
from tokenizers import Tokenizer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from akm_dashboard import AKMDashboardRenderer, HardwareMonitor, write_atomic_json  # noqa: E402
from phytosim_v2.akm_encdec import (  # noqa: E402
    PaperEncoderDecoderAKM,
    verify_encoder_conditioning_influence,
    verify_no_encdec_target_leakage,
)
from train_akm_v2 import (  # noqa: E402
    _acquire_lock,
    _append_jsonl,
    _iter_cached_shard_batches,
    _release_lock,
    evaluate_validation,
)


@torch.inference_mode()
def quick_sample_eval(model: PaperEncoderDecoderAKM, tok: Tokenizer, device: torch.device, prompt: str = "What causes late blight in potatoes?") -> dict[str, Any]:
    was_train = model.training
    model.eval()
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src = torch.tensor([[bos, *tok.encode(prompt).ids[:128], eos]], dtype=torch.long, device=device)
    smask = torch.ones_like(src, dtype=torch.bool)
    mem, mmask = model.encode(src, smask)
    tgt = [bos]
    for _ in range(32):
        tin = torch.tensor([tgt], dtype=torch.long, device=device)
        x = model.drop(model.tokens(tin))
        for blk in model.decoder:
            x = blk(x, mem, mmask)
        h = model.dec_norm(x)
        logits = F.linear(h[:, -1], model.tokens.weight) if model.tie_embeddings else model.lm_head(h[:, -1])
        nxt = int(logits.argmax(dim=-1).item())
        if nxt == eos:
            break
        tgt.append(nxt)
    text = tok.decode(tgt[1:])
    words = text.lower().split()
    d1 = len(set(words)) / max(1, len(words)) if words else 0.0
    model.train(was_train)
    return {"prompt": prompt, "greedy": text[:160], "distinct_1": round(d1, 4), "tokens": len(tgt) - 1}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/paper_v2.json")
    p.add_argument("--work", type=Path, default=ROOT / "runs/akm-paper-v2-stable01")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "runs/akm-paper-v2/token_cache")
    p.add_argument("--tokenizer", type=Path, default=ROOT / "runs/akm-paper-v2/tokenizer_v3_16384.json")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-spike-threshold", type=float, default=100.0)
    p.add_argument("--max-consecutive-skips", type=int, default=10)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--eval-every-steps", type=int, default=1000)
    p.add_argument("--save-every-steps", type=int, default=1000)
    p.add_argument("--milestone-every-steps", type=int, default=5000)
    p.add_argument("--max-val-batches", type=int, default=120)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--no-dashboard", action="store_true")
    args = p.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    lock_path = work / "train.lock"
    _acquire_lock(lock_path)

    hw = HardwareMonitor(work_dir=work, interval=1.5)
    hw.start()
    use_dash = not args.no_dashboard
    console = Console() if use_dash else None
    renderer = AKMDashboardRenderer(work_dir=work) if use_dash else None

    events_path = work / "events.jsonl"
    steps_path = work / "metrics_steps.jsonl"
    evals_path = work / "metrics_evals.jsonl"
    epochs_path = work / "metrics_epochs.jsonl"
    state_path = work / "telemetry_state.json"

    if args.fresh:
        for fn in ("events.jsonl", "metrics_steps.jsonl", "metrics_evals.jsonl", "metrics_epochs.jsonl"):
            (work / fn).unlink(missing_ok=True)

    events_buf: deque[str] = deque(maxlen=12)
    loss_hist: deque[float] = deque(maxlen=40)

    def log_event(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        events_buf.append(f"[{ts}] {msg}")
        _append_jsonl(events_path, {"time": ts, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "msg": msg})

    tok = Tokenizer.from_file(str(args.tokenizer))
    bos, eos, pad = tok.token_to_id("<bos>"), tok.token_to_id("<eos>"), tok.token_to_id("<pad>")
    assert tok.get_vocab_size() == int(cfg.get("akm_vocab_size", 16384)) and None not in (bos, eos, pad), "Tokenizer validation failed"

    train_metas = sorted(args.cache_dir.glob("pretrain_train_part_*.meta.json"))
    train_metas = [json.loads(mp.read_text(encoding="utf-8")) for mp in train_metas]
    val_meta_p = args.cache_dir / "pretrain_val.meta.json"
    val_meta = json.loads(val_meta_p.read_text(encoding="utf-8")) if val_meta_p.exists() else None

    token_budget = int(cfg.get("akm_token_budget", 2048))
    accum = int(cfg.get("akm_accumulation", 4))
    epoch_tokens_total = sum(int(m["target_tokens"]) for m in train_metas)
    epoch_steps_total = sum(int(m["optimizer_steps"]) for m in train_metas)
    total_planned_tokens = epoch_tokens_total * args.epochs
    total_planned_steps = min(epoch_steps_total * args.epochs, args.max_steps) if args.max_steps else (epoch_steps_total * args.epochs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = PaperEncoderDecoderAKM(
        vocab_size=tok.get_vocab_size(),
        width=int(cfg.get("akm_width", 768)),
        heads=int(cfg.get("akm_heads", 12)),
        encoder_layers=int(cfg.get("akm_encoder_layers", 6)),
        decoder_layers=int(cfg.get("akm_decoder_layers", 6)),
        ffn_mult=int(cfg.get("akm_ffn_mult", 4)),
        dropout=float(cfg.get("akm_dropout", 0.10)),
        checkpoint_blocks=bool(cfg.get("akm_checkpoint_blocks", True)),
        qk_norm=True,
        fp32_attn=True,
        res_scale_init=True,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=float(cfg.get("akm_weight_decay", 1e-5)),
        fused=True if amp else None,
    )
    sched_total = max(args.warmup_steps + 100, epoch_steps_total * args.epochs)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return max(0.02, (step_idx + 1) / max(1, args.warmup_steps))
        prog = (step_idx - args.warmup_steps) / max(1, sched_total - args.warmup_steps)
        return max(0.10, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    state: dict[str, Any] = {
        "status": "PREPARING",
        "pid": os.getpid(),
        "model_name": "PaperEncoderDecoderAKM 6+6 RoPE + QK-Norm",
        "corpus_name": "text_v3",
        "param_count": param_count,
        "epoch": 0,
        "max_epochs": args.epochs,
        "global_step": 0,
        "total_planned_steps": total_planned_steps,
        "epoch_tokens_done": 0,
        "epoch_tokens_total": epoch_tokens_total,
        "total_tokens_done": 0,
        "total_tokens_planned": total_planned_tokens,
        "unique_corpus_coverage_pct": 0.0,
        "current_shard": train_metas[0]["shard"],
        "prep_docs_done": 1,
        "prep_docs_total": 1,
        "prep_shard": "token_cache (verified)",
        "prep_status": "Ready",
        "inst_tok_s": None,
        "avg_tok_s": None,
        "elapsed_seconds": 0.0,
        "remaining_seconds": None,
        "train_loss": None,
        "ma_loss": None,
        "val_loss": None,
        "best_val_loss": None,
        "train_ppl": None,
        "val_ppl": None,
        "lr": args.lr,
        "grad_norm": None,
        "clipped_grad_norm": None,
        "skipped_updates": 0,
        "token_budget": token_budget,
        "accumulation": accum,
        "patience_used": 0,
        "max_patience": int(cfg.get("akm_patience", 3)),
        "latest_ckpt": "N/A",
        "latest_ckpt_mib": None,
        "best_ckpt": "N/A",
        "best_ckpt_mib": None,
        "last_save_time": "N/A",
        "resume_status": "Fresh",
        "next_ckpt": f"step {args.save_every_steps}",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    last_ckpt = work / "last.pt"
    best_ckpt = work / "best.pt"
    start_epoch, start_sh, start_b, prior_elapsed = 0, 0, 0, 0.0
    if last_ckpt.exists() and not args.fresh:
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"])
        start_sh = int(ck["shard_idx"])
        start_b = int(ck["batch_idx"])
        state["global_step"] = int(ck["global_step"])
        state["total_tokens_done"] = int(ck["total_tokens_done"])
        state["epoch_tokens_done"] = int(ck["epoch_tokens_done"])
        state["best_val_loss"] = ck.get("best_val_loss")
        state["patience_used"] = int(ck.get("patience_used", 0))
        prior_elapsed = float(ck.get("elapsed_seconds", 0.0))
        state["resume_status"] = f"Resumed ep {start_epoch} step {state['global_step']}"
        log_event(f"Resumed stabilized ckpt ep {start_epoch} step {state['global_step']:,}")
        del ck
    else:
        log_event(f"Clean stabilized init ({param_count:,} params, QK-Norm+FP32Attn+ResScale, lr={args.lr:.1e})")

    # Independent pre-training validation: zero leakage + encoder conditioning
    b_it = _iter_cached_shard_batches(args.cache_dir, train_metas[0], bos, eos, token_budget)
    b0 = next(b_it)
    b1 = next(b_it, b0)
    s0, m0, ti0, _ = [x.to(device) for x in b0]
    s1, m1, _, _ = [x.to(device) for x in b1]
    verify_no_encdec_target_leakage(model, s0, m0, ti0)
    if s1.size(0) == s0.size(0):
        pass
    s_alt = torch.roll(s0, shifts=1, dims=0)
    m_alt = torch.roll(m0, shifts=1, dims=0)
    enc_diff = verify_encoder_conditioning_influence(model, s0, m0, s_alt, m_alt, ti0)
    log_event(f"Validated zero target leakage & encoder conditioning (diff={enc_diff:.3f}).")

    last_ui_ts = 0.0
    live_ctx: Live | None = None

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

    def save_ckpt(path: Path, ep: int, sh_i: int, b_i: int, label: str) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": {**cfg, "akm_qk_norm": True, "akm_fp32_attn": True, "akm_res_scale_init": True, "akm_learning_rate": args.lr},
                "epoch": ep,
                "shard_idx": sh_i,
                "batch_idx": b_i,
                "global_step": state["global_step"],
                "total_tokens_done": state["total_tokens_done"],
                "epoch_tokens_done": state["epoch_tokens_done"],
                "best_val_loss": state["best_val_loss"],
                "patience_used": state["patience_used"],
                "elapsed_seconds": state["elapsed_seconds"],
            },
            tmp,
        )
        tmp.replace(path)
        sz = path.stat().st_size / (1024 ** 2)
        state["last_save_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if path == last_ckpt:
            state["latest_ckpt"], state["latest_ckpt_mib"] = path.name, sz
        elif path == best_ckpt:
            state["best_ckpt"], state["best_ckpt_mib"] = path.name, sz
        log_event(f"Saved {label}: {path.name} ({sz:.1f} MiB)")

    stop_req = False
    signal.signal(signal.SIGINT, lambda _s, _f: globals().__setitem__("_stop", True) or None)

    def _on_sig(_s, _f) -> None:
        nonlocal stop_req
        stop_req = True

    signal.signal(signal.SIGINT, _on_sig)

    try:
        if use_dash and console is not None:
            live_ctx = Live(console=console, refresh_per_second=1.0, screen=True)
            live_ctx.__enter__()

        state["status"] = "RUNNING"
        publish(force=True)

        run_t0 = time.perf_counter()
        tok0 = int(state["total_tokens_done"])
        ma_win: deque[float] = deque(maxlen=50)
        consec_skips = 0
        aborted = False
        cur_ep, cur_sh, cur_b = start_epoch, start_sh, start_b

        model.train()
        opt.zero_grad(set_to_none=True)

        for ep in range(start_epoch, args.epochs):
            if stop_req or aborted or (args.max_steps and state["global_step"] >= args.max_steps):
                break
            cur_ep = ep
            state["epoch"] = ep
            if ep > start_epoch:
                state["epoch_tokens_done"] = 0
                start_sh, start_b = 0, 0

            for sh_idx in range(start_sh, len(train_metas)):
                if stop_req or aborted or (args.max_steps and state["global_step"] >= args.max_steps):
                    break
                cur_sh = sh_idx
                meta = train_metas[sh_idx]
                state["current_shard"] = meta["shard"]
                micro_tok = 0
                step_loss_acc = torch.zeros((), device=device)
                step_t0 = time.perf_counter()

                for b_idx, batch in enumerate(_iter_cached_shard_batches(args.cache_dir, meta, bos, eos, token_budget)):
                    if ep == start_epoch and sh_idx == start_sh and b_idx < start_b:
                        continue
                    if stop_req or aborted or (args.max_steps and state["global_step"] >= args.max_steps):
                        break
                    cur_b = b_idx + 1

                    src, smask, tin, ty = [x.to(device, non_blocking=True) for x in batch]
                    n_tok = int((ty != -100).sum().item())
                    with torch.autocast(device.type, dtype=dtype, enabled=amp):
                        logits = model(tin, src, smask)
                    loss = F.cross_entropy(logits.float().flatten(0, 1), ty.flatten(), ignore_index=-100) / accum
                    loss.backward()
                    step_loss_acc += loss.detach()
                    micro_tok += n_tok

                    if (b_idx + 1) % accum == 0:
                        raw_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                        step_loss = float(step_loss_acc.item())
                        step_loss_acc.zero_()

                        if (not math.isfinite(raw_gn)) or raw_gn > args.grad_spike_threshold or (not math.isfinite(step_loss)):
                            opt.zero_grad(set_to_none=True)
                            consec_skips += 1
                            state["skipped_updates"] = int(state["skipped_updates"]) + 1
                            log_event(f"SPIKE SKIPPED step~{state['global_step']+1}: raw_gn={raw_gn:.2f} loss={step_loss:.3f} ({consec_skips}/{args.max_consecutive_skips})")
                            micro_tok = 0
                            if consec_skips >= args.max_consecutive_skips:
                                aborted = True
                                state["status"] = "ABORTED_INSTABILITY"
                                log_event("ABORTED: Persistent numerical instability exceeded consecutive skip limit.")
                                break
                            publish(force=False)
                            continue

                        consec_skips = 0
                        clipped_gn = min(raw_gn, args.grad_clip)
                        opt.step()
                        scheduler.step()
                        opt.zero_grad(set_to_none=True)

                        now = time.perf_counter()
                        dt = max(1e-6, now - step_t0)
                        inst_tps = micro_tok / dt
                        step_t0 = now

                        state["global_step"] += 1
                        state["epoch_tokens_done"] += micro_tok
                        state["total_tokens_done"] += micro_tok
                        micro_tok = 0

                        elapsed = prior_elapsed + (now - run_t0)
                        avg_tps = (state["total_tokens_done"] - tok0) / max(1e-6, now - run_t0)
                        rem_tok = max(0, total_planned_tokens - state["total_tokens_done"])
                        rem_s = (rem_tok / avg_tps) if avg_tps > 1e-3 else None

                        ma_win.append(step_loss)
                        loss_hist.append(step_loss)
                        ma_loss = sum(ma_win) / len(ma_win)
                        cur_lr = float(scheduler.get_last_lr()[0])

                        state["train_loss"] = step_loss
                        state["ma_loss"] = ma_loss
                        state["train_ppl"] = math.exp(min(20.0, step_loss))
                        state["lr"] = cur_lr
                        state["grad_norm"] = raw_gn
                        state["clipped_grad_norm"] = clipped_gn
                        state["inst_tok_s"] = inst_tps
                        state["avg_tok_s"] = avg_tps
                        state["elapsed_seconds"] = elapsed
                        state["remaining_seconds"] = rem_s
                        state["unique_corpus_coverage_pct"] = min(
                            100.0, 100.0 * min(state["total_tokens_done"], epoch_tokens_total) / max(1, epoch_tokens_total)
                        )

                        _append_jsonl(steps_path, {
                            "step": state["global_step"],
                            "epoch": ep,
                            "shard": meta["shard"],
                            "train_loss": round(step_loss, 5),
                            "ma_loss": round(ma_loss, 5),
                            "lr": cur_lr,
                            "raw_grad_norm": round(raw_gn, 4),
                            "clipped_grad_norm": round(clipped_gn, 4),
                            "inst_tok_s": round(inst_tps, 1),
                            "total_tokens_done": state["total_tokens_done"],
                        })

                        if args.eval_every_steps and state["global_step"] % args.eval_every_steps == 0 and val_meta is not None:
                            v_loss, v_ppl = evaluate_validation(
                                model, val_meta, args.cache_dir, bos, eos, token_budget, device, amp, dtype,
                                max_val_batches=args.max_val_batches,
                            )
                            gen = quick_sample_eval(model, tok, device)
                            state["val_loss"] = v_loss
                            state["val_ppl"] = v_ppl
                            if state.get("best_val_loss") is None or v_loss < float(state["best_val_loss"]):
                                state["best_val_loss"] = v_loss
                                save_ckpt(best_ckpt, ep, sh_idx, b_idx + 1, f"best step={state['global_step']} val={v_loss:.4f}")
                            _append_jsonl(evals_path, {
                                "step": state["global_step"],
                                "total_tokens_done": state["total_tokens_done"],
                                "val_loss": round(v_loss, 5),
                                "val_ppl": round(v_ppl, 2),
                                "ma_loss": round(ma_loss, 5),
                                "raw_grad_norm": round(raw_gn, 4),
                                **gen,
                            })
                            log_event(f"Eval step {state['global_step']}: val={v_loss:.4f} (PPL={v_ppl:.1f}) gen={gen['greedy'][:48]!r}")

                        if state["global_step"] % args.save_every_steps == 0:
                            save_ckpt(last_ckpt, ep, sh_idx, b_idx + 1, f"step {state['global_step']}")
                        if args.milestone_every_steps and state["global_step"] % args.milestone_every_steps == 0:
                            save_ckpt(work / f"step_{state['global_step']}.pt", ep, sh_idx, b_idx + 1, f"milestone {state['global_step']}")
                        publish(force=False)

                start_b = 0

            if stop_req or aborted:
                break
            if not (args.max_steps and state["global_step"] >= args.max_steps):
                state["epoch_tokens_done"] = 0
                save_ckpt(last_ckpt, ep + 1, 0, 0, f"epoch {ep} end")
                if val_meta is not None:
                    v_loss, v_ppl = evaluate_validation(
                        model, val_meta, args.cache_dir, bos, eos, token_budget, device, amp, dtype,
                        max_val_batches=args.max_val_batches,
                    )
                    state["val_loss"] = v_loss
                    state["val_ppl"] = v_ppl
                    if state.get("best_val_loss") is None or v_loss < float(state["best_val_loss"]):
                        state["best_val_loss"] = v_loss
                        save_ckpt(best_ckpt, ep + 1, 0, 0, f"best ep={ep} val={v_loss:.4f}")
                    _append_jsonl(epochs_path, {
                        "epoch": ep,
                        "val_loss": round(v_loss, 5),
                        "val_ppl": round(v_ppl, 2),
                        "global_step": state["global_step"],
                        "total_tokens_done": state["total_tokens_done"],
                    })

        if aborted:
            save_ckpt(last_ckpt, cur_ep, cur_sh, cur_b, "aborted instability")
            raise RuntimeError("Aborted due to persistent numerical instability.")
        elif stop_req:
            state["status"] = "INTERRUPTED"
            save_ckpt(last_ckpt, cur_ep, cur_sh, cur_b, "interrupt")
        elif args.max_steps and state["global_step"] >= args.max_steps:
            state["status"] = "PAUSED"
            save_ckpt(last_ckpt, cur_ep, cur_sh, cur_b, f"gate step={state['global_step']}")
        else:
            state["status"] = "COMPLETED"
            save_ckpt(last_ckpt, args.epochs, 0, 0, "final")
        publish(force=True)
        if not use_dash:
            print(
                f"STABLE_AKM_END: status={state['status']} step={state['global_step']} "
                f"tokens={state['total_tokens_done']:,} ma_loss={state.get('ma_loss')} "
                f"val_loss={state.get('val_loss')} raw_gn={state.get('grad_norm')} skips={state['skipped_updates']}",
                flush=True,
            )
    finally:
        if live_ctx is not None:
            live_ctx.__exit__(None, None, None)
        hw.stop()
        _release_lock(lock_path)


if __name__ == "__main__":
    main()
