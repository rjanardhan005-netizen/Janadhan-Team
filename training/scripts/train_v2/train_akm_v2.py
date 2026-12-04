"""Train, benchmark, and monitor Published Encoder-Decoder RoPE AKM (d=768, 12 heads, 4x FFN, text_v3)."""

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

import numpy as np
import psutil
import torch
from rich.console import Console
from rich.live import Live
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from akm_dashboard import (  # noqa: E402
    AKMDashboardRenderer,
    HardwareMonitor,
    write_atomic_json,
)
from phytosim_v2.akm_encdec import (  # noqa: E402
    PaperEncoderDecoderAKM,
    audit_akm_architectures,
    dynamic_encdec_batches,
    pack_encdec_pretrain_pairs,
    verify_no_encdec_target_leakage,
)


def train_domain_bpe(jsonl_paths: list[Path], out_tok: Path, vocab_size: int = 16384, max_docs: int = 250000) -> Tokenizer:
    """Train domain-specific BPE tokenizer over agriculture corpus shards."""
    special = ["<pad>", "<bos>", "<eos>", "<reply>"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def doc_iter():
        n = 0
        for p in jsonl_paths:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        yield json.loads(line)["text"]
                        n += 1
                        if n >= max_docs:
                            return
                    except Exception:
                        continue

    tok.train_from_iterator(doc_iter(), trainer)
    out_tok.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_tok))
    return tok


def benchmark_variants_gpu(vocab_size: int = 16384, seq_len: int = 256, batch_size: int = 2) -> list[dict[str, Any]]:
    """Measure exact parameters, CUDA peak VRAM, and tokens/s across all 3 AKM interpretations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        ("12_enc_12_dec_768_rope", 12, 12),
        ("6_enc_6_dec_768_rope", 6, 6),
        ("12_dec_only_768_rope", 0, 12),
    ]
    rows = []
    for name, enc_l, dec_l in specs:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            m = PaperEncoderDecoderAKM(
                vocab_size=vocab_size, width=768, heads=12,
                encoder_layers=enc_l, decoder_layers=dec_l, checkpoint_blocks=True,
            ).to(device)
            params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-5)
            src = torch.randint(0, vocab_size, (batch_size, seq_len // 2), device=device) if enc_l > 0 else None
            tgt = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
            amp = device.type == "cuda"
            dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
            t0 = time.perf_counter()
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=dtype, enabled=amp):
                    logits = m(tgt[:, :-1], src)
                    loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
            if amp:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if amp else 0.0
            rows.append({
                "variant": name,
                "trainable_parameters": params,
                "status": "ok",
                "batch_size": batch_size,
                "seq_len": seq_len,
                "tokens_per_sec": round((3 * batch_size * (seq_len - 1)) / max(1e-6, dt), 1),
                "cuda_peak_allocated_mib": round(peak_mib, 1),
            })
            del m, opt
        except torch.cuda.OutOfMemoryError:
            rows.append({"variant": name, "status": "oom_on_gpu", "batch_size": batch_size, "seq_len": seq_len})
    return rows


def _count_jsonl_lines(paths: list[Path], max_docs_per_shard: int | None = None) -> int:
    total = 0
    for p in paths:
        n = 0
        with p.open("rb") as fh:
            for _ in fh:
                n += 1
                if max_docs_per_shard and n >= max_docs_per_shard:
                    break
        total += n
    return total


def _cache_shard_tokens(
    jsonl_path: Path,
    cache_dir: Path,
    tok: Tokenizer,
    bos: int,
    eos: int,
    token_budget: int,
    accum: int,
    on_progress: Any,
    docs_done_offset: int,
    docs_total: int,
    max_docs: int | None = None,
) -> dict[str, Any]:
    """Tokenize one JSONL shard into uint16 flat tokens + int32 doc lengths, recording exact target tokens & steps."""
    suffix = f"_max{max_docs}" if max_docs else ""
    bin_path = cache_dir / f"{jsonl_path.stem}{suffix}.bin"
    len_path = cache_dir / f"{jsonl_path.stem}{suffix}.len.npy"
    meta_path = cache_dir / f"{jsonl_path.stem}{suffix}.meta.json"

    if meta_path.exists() and bin_path.exists() and len_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("token_budget", -1)) == token_budget and int(meta.get("accum", -1)) == accum:
            on_progress(docs_done_offset + int(meta["docs"]), docs_total, jsonl_path.name)
            return meta

    lengths: list[int] = []
    target_tokens = 0
    micro_batches = 0
    docs_seen = 0
    chunk_seqs: list[list[int]] = []
    batch_texts: list[str] = []

    with bin_path.open("wb") as bfh, jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if max_docs and docs_seen >= max_docs:
                break
            try:
                txt = json.loads(line).get("text") or ""
            except Exception:
                continue
            if not txt:
                continue
            batch_texts.append(txt)
            docs_seen += 1
            if len(batch_texts) >= 512:
                encs = tok.encode_batch(batch_texts)
                batch_texts.clear()
                for enc in encs:
                    ids = enc.ids
                    if not ids:
                        continue
                    arr = np.asarray(ids, dtype=np.uint16)
                    bfh.write(arr.tobytes())
                    lengths.append(len(ids))
                    chunk_seqs.append(ids)
                if len(chunk_seqs) >= 2000:
                    pairs = pack_encdec_pretrain_pairs(chunk_seqs, bos, eos, max_src_len=256, max_tgt_len=256)
                    chunk_seqs.clear()
                    batches = dynamic_encdec_batches(pairs, token_budget=token_budget)
                    micro_batches += len(batches)
                    target_tokens += sum(sum(len(p[2]) for p in [pair]) for pair in pairs)
                on_progress(docs_done_offset + docs_seen, docs_total, jsonl_path.name)

        if batch_texts:
            encs = tok.encode_batch(batch_texts)
            batch_texts.clear()
            for enc in encs:
                ids = enc.ids
                if not ids:
                    continue
                arr = np.asarray(ids, dtype=np.uint16)
                bfh.write(arr.tobytes())
                lengths.append(len(ids))
                chunk_seqs.append(ids)
        if chunk_seqs:
            pairs = pack_encdec_pretrain_pairs(chunk_seqs, bos, eos, max_src_len=256, max_tgt_len=256)
            chunk_seqs.clear()
            batches = dynamic_encdec_batches(pairs, token_budget=token_budget)
            micro_batches += len(batches)
            target_tokens += sum(len(p[2]) for p in pairs)
        on_progress(docs_done_offset + docs_seen, docs_total, jsonl_path.name)

    np.save(len_path, np.asarray(lengths, dtype=np.int32))
    opt_steps = micro_batches // max(1, accum)
    meta = {
        "shard": jsonl_path.name,
        "bin": bin_path.name,
        "len_npy": len_path.name,
        "docs": len(lengths),
        "raw_tokens": int(sum(lengths)),
        "target_tokens": int(target_tokens),
        "micro_batches": int(micro_batches),
        "optimizer_steps": int(opt_steps),
        "token_budget": int(token_budget),
        "accum": int(accum),
    }
    write_atomic_json(meta_path, meta)
    return meta


def _iter_cached_shard_batches(
    cache_dir: Path,
    meta: dict[str, Any],
    bos: int,
    eos: int,
    token_budget: int,
    chunk_docs: int = 2000,
):
    """Stream pre-tokenized uint16 shard in 2,000-doc packed chunks without loading full corpus into RAM."""
    bin_path = cache_dir / meta["bin"]
    len_path = cache_dir / meta["len_npy"]
    lengths = np.load(len_path)
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r") if bin_path.stat().st_size > 0 else np.empty(0, dtype=np.uint16)
    offset = 0
    chunk_seqs: list[list[int]] = []
    for ln in lengths:
        seq = mm[offset : offset + int(ln)].tolist()
        offset += int(ln)
        chunk_seqs.append(seq)
        if len(chunk_seqs) >= chunk_docs:
            pairs = pack_encdec_pretrain_pairs(chunk_seqs, bos, eos, max_src_len=256, max_tgt_len=256)
            chunk_seqs.clear()
            for b in dynamic_encdec_batches(pairs, token_budget=token_budget):
                yield b
    if chunk_seqs:
        pairs = pack_encdec_pretrain_pairs(chunk_seqs, bos, eos, max_src_len=256, max_tgt_len=256)
        chunk_seqs.clear()
        for b in dynamic_encdec_batches(pairs, token_budget=token_budget):
            yield b


def _acquire_lock(lock_path: Path) -> None:
    if lock_path.exists():
        try:
            old_pid = int(lock_path.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid() and psutil.pid_exists(old_pid):
                raise RuntimeError(
                    f"AKM v2 training is already active under PID {old_pid}. "
                    f"Use the read-only monitor instead:\n"
                    f"  .\\.venv\\Scripts\\python.exe scripts/train_v2/akm_dashboard.py --work {lock_path.parent}"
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


@torch.inference_mode()
def evaluate_validation(
    model: PaperEncoderDecoderAKM,
    val_meta: dict[str, Any],
    cache_dir: Path,
    bos: int,
    eos: int,
    token_budget: int,
    device: torch.device,
    amp: bool,
    dtype: torch.dtype,
    max_val_batches: int = 200,
) -> tuple[float, float]:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for idx, b in enumerate(_iter_cached_shard_batches(cache_dir, val_meta, bos, eos, token_budget)):
        if idx >= max_val_batches:
            break
        src, smask, tin, ty = [x.to(device, non_blocking=True) for x in b]
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            logits = model(tin, src, smask)
            loss = F.cross_entropy(logits.flatten(0, 1), ty.flatten(), ignore_index=-100, reduction="sum")
        n_tok = int((ty != -100).sum().item())
        tot_loss += float(loss.item())
        tot_tok += n_tok
    model.train()
    mean_loss = tot_loss / max(1, tot_tok)
    ppl = math.exp(min(20.0, mean_loss))
    return mean_loss, ppl


def run_exclusive_training(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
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
    epochs_path = work / "metrics_epochs.jsonl"
    state_path = work / "telemetry_state.json"

    events_buf: deque[str] = deque(maxlen=12)
    loss_hist: deque[float] = deque(maxlen=40)
    if events_path.exists() and not args.fresh:
        for ln in events_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-12:]:
            if ln.strip():
                try:
                    obj = json.loads(ln)
                    events_buf.append(f"[{obj.get('time', '--:--:--')}] {obj.get('msg', '')}")
                except Exception:
                    pass
    if steps_path.exists() and not args.fresh:
        for ln in steps_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]:
            if ln.strip():
                try:
                    obj = json.loads(ln)
                    if obj.get("train_loss") is not None:
                        loss_hist.append(float(obj["train_loss"]))
                except Exception:
                    pass

    def log_event(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        events_buf.append(f"[{ts}] {msg}")
        _append_jsonl(events_path, {"time": ts, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "msg": msg})

    if args.fresh:
        for fn in ("events.jsonl", "metrics_steps.jsonl", "metrics_epochs.jsonl"):
            (work / fn).unlink(missing_ok=True)
        events_buf.clear()
        loss_hist.clear()

    state: dict[str, Any] = {
        "status": "PREPARING",
        "pid": os.getpid(),
        "model_name": f"PaperEncoderDecoderAKM {cfg.get('akm_encoder_layers', 6)}+{cfg.get('akm_decoder_layers', 6)} RoPE",
        "corpus_name": "text_v3",
        "param_count": None,
        "epoch": 0,
        "max_epochs": int(args.epochs or cfg.get("akm_epochs", 8)),
        "global_step": 0,
        "total_planned_steps": None,
        "epoch_tokens_done": 0,
        "epoch_tokens_total": None,
        "total_tokens_done": 0,
        "total_tokens_planned": None,
        "unique_corpus_coverage_pct": 0.0,
        "current_shard": "preparing",
        "prep_docs_done": 0,
        "prep_docs_total": 0,
        "prep_shard": "N/A",
        "prep_status": "Scanning shards...",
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
        "lr": float(cfg.get("akm_learning_rate", 1e-4)),
        "grad_norm": None,
        "token_budget": int(cfg.get("akm_token_budget", 2048)),
        "accumulation": int(cfg.get("akm_accumulation", 4)),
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

    stop_requested = False

    def _handle_sig(_sig, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)

    try:
        if use_dash and console is not None:
            live_ctx = Live(console=console, refresh_per_second=1.0, screen=True)
            live_ctx.__enter__()

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        tok_path = work / "tokenizer_v3_16384.json"
        shards = sorted((ROOT / "data/processed/text_v3").glob("pretrain_train_part_*.jsonl"))
        if args.limit_shards:
            shards = shards[: args.limit_shards]
        if not shards:
            raise FileNotFoundError("No text_v3 shards found under data/processed/text_v3")
        val_jsonl = ROOT / "data/processed/text_v3/pretrain_val.jsonl"

        if not tok_path.exists():
            log_event("Training BPE-16384 tokenizer on text_v3...")
            publish(force=True)
            tok = train_domain_bpe(shards, tok_path, vocab_size=int(cfg.get("akm_vocab_size", 16384)))
        else:
            tok = Tokenizer.from_file(str(tok_path))

        bos = tok.token_to_id("<bos>")
        eos = tok.token_to_id("<eos>")
        vocab = tok.get_vocab_size()
        token_budget = int(cfg.get("akm_token_budget", 2048))
        accum = int(cfg.get("akm_accumulation", 4))

        cache_dir = work / "token_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        all_paths = shards + ([val_jsonl] if val_jsonl.exists() else [])
        docs_total = _count_jsonl_lines(all_paths, max_docs_per_shard=args.max_docs_per_shard)
        state["prep_docs_total"] = docs_total
        log_event(f"Preparing token cache ({len(shards)} train shards, {docs_total:,} docs)...")
        publish(force=True)

        def on_prep_prog(done_d: int, tot_d: int, sh_name: str) -> None:
            state["prep_docs_done"] = done_d
            state["prep_docs_total"] = tot_d
            state["prep_shard"] = sh_name
            publish(force=False)

        train_metas: list[dict[str, Any]] = []
        docs_offset = 0
        for sp in shards:
            m = _cache_shard_tokens(
                sp, cache_dir, tok, bos, eos, token_budget, accum,
                on_prep_prog, docs_offset, docs_total, max_docs=args.max_docs_per_shard,
            )
            train_metas.append(m)
            docs_offset += int(m["docs"])

        val_meta = None
        if val_jsonl.exists():
            val_meta = _cache_shard_tokens(
                val_jsonl, cache_dir, tok, bos, eos, token_budget, accum,
                on_prep_prog, docs_offset, docs_total, max_docs=args.max_docs_per_shard,
            )

        epoch_tokens_total = sum(int(m["target_tokens"]) for m in train_metas)
        epoch_steps_total = sum(int(m["optimizer_steps"]) for m in train_metas)
        max_epochs = int(state["max_epochs"])
        total_planned_tokens = epoch_tokens_total * max_epochs
        total_planned_steps = epoch_steps_total * max_epochs
        if args.max_steps:
            total_planned_steps = min(total_planned_steps, args.max_steps)

        state["epoch_tokens_total"] = epoch_tokens_total
        state["total_tokens_planned"] = total_planned_tokens
        state["total_planned_steps"] = total_planned_steps
        state["prep_status"] = "Ready"

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = PaperEncoderDecoderAKM(
            vocab_size=vocab,
            width=int(cfg.get("akm_width", 768)),
            heads=int(cfg.get("akm_heads", 12)),
            encoder_layers=int(cfg.get("akm_encoder_layers", 6)),
            decoder_layers=int(cfg.get("akm_decoder_layers", 6)),
            ffn_mult=int(cfg.get("akm_ffn_mult", 4)),
            dropout=float(cfg.get("akm_dropout", 0.10)),
            checkpoint_blocks=bool(cfg.get("akm_checkpoint_blocks", True)),
        ).to(device)
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        state["param_count"] = param_count

        base_lr = float(cfg.get("akm_learning_rate", 1e-4))
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=float(cfg.get("akm_weight_decay", 1e-5)),
            fused=True if device.type == "cuda" else None,
        )
        warmup_steps = min(500, max(10, total_planned_steps // 20))

        def lr_lambda(step_idx: int) -> float:
            if step_idx < warmup_steps:
                return max(0.05, (step_idx + 1) / max(1, warmup_steps))
            prog = (step_idx - warmup_steps) / max(1, total_planned_steps - warmup_steps)
            return max(0.10, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        amp = device.type == "cuda"
        dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16

        last_ckpt = work / "last.pt"
        best_ckpt = work / "best.pt"
        start_epoch = 0
        start_shard_idx = 0
        start_batch_idx = 0
        prior_elapsed = 0.0

        if last_ckpt.exists() and not args.fresh:
            ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
            if "optimizer" in ckpt and "epoch" in ckpt:
                model.load_state_dict(ckpt["model"])
                opt.load_state_dict(ckpt["optimizer"])
                if "scheduler" in ckpt:
                    scheduler.load_state_dict(ckpt["scheduler"])
                start_epoch = int(ckpt["epoch"])
                start_shard_idx = int(ckpt.get("shard_idx", 0))
                start_batch_idx = int(ckpt.get("batch_idx", 0))
                state["global_step"] = int(ckpt.get("global_step", 0))
                state["total_tokens_done"] = int(ckpt.get("total_tokens_done", 0))
                state["epoch_tokens_done"] = int(ckpt.get("epoch_tokens_done", 0))
                state["best_val_loss"] = ckpt.get("best_val_loss")
                state["patience_used"] = int(ckpt.get("patience_used", 0))
                prior_elapsed = float(ckpt.get("elapsed_seconds", 0.0))
                state["resume_status"] = f"Resumed ep {start_epoch} step {state['global_step']}"
                log_event(f"Resumed checkpoint from ep {start_epoch}, step {state['global_step']:,}")
            else:
                state["resume_status"] = "Fresh (ignored weights-only probe ckpt)"
                log_event("Starting fresh full training run (probe last.pt ignored)")
        else:
            log_event(f"Starting fresh training run ({param_count:,} params, {epoch_tokens_total:,} tok/epoch)")

        if best_ckpt.exists():
            state["best_ckpt"] = best_ckpt.name
            state["best_ckpt_mib"] = best_ckpt.stat().st_size / (1024 ** 2)
        if last_ckpt.exists():
            state["latest_ckpt"] = last_ckpt.name
            state["latest_ckpt_mib"] = last_ckpt.stat().st_size / (1024 ** 2)

        def save_checkpoint(path: Path, ep: int, sh_idx: int, b_idx: int, label: str) -> None:
            tmp = path.with_suffix(".tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "config": cfg,
                    "epoch": ep,
                    "shard_idx": sh_idx,
                    "batch_idx": b_idx,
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
            sz_mib = path.stat().st_size / (1024 ** 2)
            state["last_save_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            if path == last_ckpt:
                state["latest_ckpt"] = path.name
                state["latest_ckpt_mib"] = sz_mib
            elif path == best_ckpt:
                state["best_ckpt"] = path.name
                state["best_ckpt_mib"] = sz_mib
            log_event(f"Saved {label}: {path.name} ({sz_mib:.1f} MiB)")

        # Verify zero leakage on first training batch before loop
        first_batch = next(_iter_cached_shard_batches(cache_dir, train_metas[0], bos, eos, token_budget))
        s0, m0, ti0, _ = [x.to(device) for x in first_batch]
        verify_no_encdec_target_leakage(model, s0, m0, ti0)
        log_event("Verified zero encoder-decoder target leakage.")

        state["status"] = "RUNNING"
        publish(force=True)

        run_t0 = time.perf_counter()
        session_tok0 = int(state["total_tokens_done"])
        ma_window: deque[float] = deque(loss_hist, maxlen=50)
        max_patience = int(state["max_patience"])
        grad_clip = float(cfg.get("grad_clip", 1.0))

        model.train()
        opt.zero_grad(set_to_none=True)
        cur_ep = start_epoch
        cur_sh_idx = start_shard_idx
        cur_b_idx = start_batch_idx

        for ep in range(start_epoch, max_epochs):
            if stop_requested or (args.max_steps and state["global_step"] >= args.max_steps):
                break
            cur_ep = ep
            state["epoch"] = ep
            if ep > start_epoch:
                state["epoch_tokens_done"] = 0
                start_shard_idx = 0
                start_batch_idx = 0

            ep_loss_sum = 0.0
            ep_steps = 0

            for sh_idx in range(start_shard_idx, len(train_metas)):
                if stop_requested or (args.max_steps and state["global_step"] >= args.max_steps):
                    break
                cur_sh_idx = sh_idx
                meta = train_metas[sh_idx]
                state["current_shard"] = meta["shard"]
                micro_tok = 0
                step_loss_acc = torch.zeros((), device=device)
                step_t0 = time.perf_counter()

                for b_idx, batch in enumerate(_iter_cached_shard_batches(cache_dir, meta, bos, eos, token_budget)):
                    if ep == start_epoch and sh_idx == start_shard_idx and b_idx < start_batch_idx:
                        continue
                    if stop_requested or (args.max_steps and state["global_step"] >= args.max_steps):
                        break
                    cur_b_idx = b_idx + 1

                    src, smask, tin, ty = [x.to(device, non_blocking=True) for x in batch]
                    n_tok = int((ty != -100).sum().item())
                    with torch.autocast(device.type, dtype=dtype, enabled=amp):
                        logits = model(tin, src, smask)
                        loss = F.cross_entropy(logits.flatten(0, 1), ty.flatten(), ignore_index=-100) / accum
                    loss.backward()
                    step_loss_acc += loss.detach()
                    micro_tok += n_tok

                    if (b_idx + 1) % accum == 0:
                        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
                        opt.step()
                        scheduler.step()
                        opt.zero_grad(set_to_none=True)

                        step_loss = float(step_loss_acc.item())
                        step_loss_acc.zero_()
                        now = time.perf_counter()
                        dt = max(1e-6, now - step_t0)
                        inst_tps = micro_tok / dt
                        step_t0 = now

                        state["global_step"] += 1
                        state["epoch_tokens_done"] += micro_tok
                        state["total_tokens_done"] += micro_tok
                        micro_tok = 0

                        elapsed = prior_elapsed + (now - run_t0)
                        session_tok = state["total_tokens_done"] - session_tok0
                        avg_tps = session_tok / max(1e-6, now - run_t0)
                        rem_tok = max(0, total_planned_tokens - state["total_tokens_done"])
                        rem_s = (rem_tok / avg_tps) if avg_tps > 1e-3 else None

                        ma_window.append(step_loss)
                        loss_hist.append(step_loss)
                        ma_loss = sum(ma_window) / len(ma_window)
                        cur_lr = float(scheduler.get_last_lr()[0])

                        ep_loss_sum += step_loss
                        ep_steps += 1
                        state["train_loss"] = step_loss
                        state["ma_loss"] = ma_loss
                        state["train_ppl"] = math.exp(min(20.0, step_loss))
                        state["lr"] = cur_lr
                        state["grad_norm"] = gnorm
                        state["inst_tok_s"] = inst_tps
                        state["avg_tok_s"] = avg_tps
                        state["elapsed_seconds"] = elapsed
                        state["remaining_seconds"] = rem_s
                        state["unique_corpus_coverage_pct"] = min(
                            100.0,
                            100.0 * min(state["total_tokens_done"], epoch_tokens_total) / max(1, epoch_tokens_total),
                        )
                        next_save = ((state["global_step"] // args.save_every_steps) + 1) * args.save_every_steps
                        state["next_ckpt"] = f"step {next_save:,} / ep {ep} end"

                        _append_jsonl(
                            steps_path,
                            {
                                "step": state["global_step"],
                                "epoch": ep,
                                "shard": meta["shard"],
                                "train_loss": round(step_loss, 5),
                                "ma_loss": round(ma_loss, 5),
                                "lr": cur_lr,
                                "grad_norm": round(gnorm, 4),
                                "inst_tok_s": round(inst_tps, 1),
                                "total_tokens_done": state["total_tokens_done"],
                            },
                        )

                        if state["global_step"] % args.save_every_steps == 0:
                            save_checkpoint(last_ckpt, ep, sh_idx, b_idx + 1, f"step {state['global_step']}")
                        publish(force=False)

                start_batch_idx = 0

            if stop_requested:
                break

            # End-of-epoch checkpoint & validation
            state["epoch_tokens_done"] = 0
            save_checkpoint(last_ckpt, ep + 1, 0, 0, f"epoch {ep} end")
            if val_meta is not None and not (args.max_steps and state["global_step"] >= args.max_steps):
                state["status"] = "VALIDATING"
                publish(force=True)
                v_loss, v_ppl = evaluate_validation(
                    model, val_meta, cache_dir, bos, eos, token_budget, device, amp, dtype,
                    max_val_batches=args.max_val_batches,
                )
                state["val_loss"] = v_loss
                state["val_ppl"] = v_ppl
                best_val = state.get("best_val_loss")
                if best_val is None or v_loss < float(best_val):
                    state["best_val_loss"] = v_loss
                    state["patience_used"] = 0
                    save_checkpoint(best_ckpt, ep + 1, 0, 0, f"best val={v_loss:.4f}")
                else:
                    state["patience_used"] = int(state["patience_used"]) + 1
                    log_event(f"Val {v_loss:.4f} did not improve best {best_val:.4f} (patience {state['patience_used']}/{max_patience})")

                _append_jsonl(
                    epochs_path,
                    {
                        "epoch": ep,
                        "train_loss": round(ep_loss_sum / max(1, ep_steps), 5),
                        "val_loss": round(v_loss, 5),
                        "val_ppl": round(v_ppl, 3),
                        "best_val_loss": round(float(state["best_val_loss"]), 5),
                        "global_step": state["global_step"],
                        "total_tokens_done": state["total_tokens_done"],
                    },
                )
                state["status"] = "RUNNING"
                publish(force=True)
                if int(state["patience_used"]) >= max_patience:
                    log_event(f"Early stopping triggered at epoch {ep}.")
                    break

        if stop_requested:
            state["status"] = "INTERRUPTED"
            save_checkpoint(last_ckpt, cur_ep, cur_sh_idx, cur_b_idx, "interrupt recovery")
            log_event("Interrupted safely by user; checkpoint saved for --resume.")
        elif args.max_steps and state["global_step"] >= args.max_steps:
            state["status"] = "PAUSED"
            save_checkpoint(last_ckpt, cur_ep, cur_sh_idx, cur_b_idx, f"max_steps={args.max_steps}")
            log_event(f"Paused cleanly at max_steps={state['global_step']:,} ({state['total_tokens_done']:,} tokens).")
        else:
            state["status"] = "COMPLETED"
            save_checkpoint(last_ckpt, state["epoch"] + 1, 0, 0, "final")
            log_event(f"Training completed at step {state['global_step']:,} ({state['total_tokens_done']:,} tokens).")
        publish(force=True)
        if not use_dash:
            print(
                f"Status={state['status']} step={state['global_step']} "
                f"tokens={state['total_tokens_done']:,} loss={state.get('train_loss')} "
                f"val_loss={state.get('val_loss')}",
                flush=True,
            )
    finally:
        if live_ctx is not None:
            live_ctx.__exit__(None, None, None)
        hw.stop()
        _release_lock(lock_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/paper_v2.json")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--benchmark-variants", action="store_true")
    p.add_argument("--train-tokenizer", action="store_true")
    p.add_argument("--train-exclusive", action="store_true", help="Train 111.82M Enc-Dec AKM with BF16, SDPA, fused AdamW, token cache, & Rich dashboard")
    p.add_argument("--max-steps", type=int, help="Optional cap on optimizer steps")
    p.add_argument("--epochs", type=int, help="Override akm_epochs from config")
    p.add_argument("--save-every-steps", type=int, default=500)
    p.add_argument("--max-val-batches", type=int, default=200)
    p.add_argument("--limit-shards", type=int, help="Optional shard cap for bounded verification tests")
    p.add_argument("--max-docs-per-shard", type=int, help="Optional doc cap per shard for bounded verification tests")
    p.add_argument("--fresh", action="store_true", help="Ignore prior checkpoints and logs")
    p.add_argument("--no-dashboard", action="store_true", help="Disable Rich Live terminal UI (headless JSONL logging only)")
    args = p.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.work.mkdir(parents=True, exist_ok=True)
    if args.audit_only:
        report = {"vocab_16384": audit_akm_architectures(16384), "vocab_8192": audit_akm_architectures(8192)}
        (args.work / "akm_architecture_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    if args.benchmark_variants:
        res = benchmark_variants_gpu(vocab_size=int(cfg.get("akm_vocab_size", 16384)))
        (args.work / "akm_variant_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    if args.train_tokenizer:
        shards = sorted((ROOT / "data/processed/text_v3").glob("pretrain_train_part_*.jsonl"))
        if not shards:
            raise FileNotFoundError("No text_v3 shards found under data/processed/text_v3")
        tok_out = args.work / "tokenizer_v3_16384.json"
        train_domain_bpe(shards, tok_out, vocab_size=int(cfg.get("akm_vocab_size", 16384)))
        print("Saved domain BPE tokenizer:", tok_out)
    if args.train_exclusive:
        run_exclusive_training(args, cfg)


if __name__ == "__main__":
    main()
