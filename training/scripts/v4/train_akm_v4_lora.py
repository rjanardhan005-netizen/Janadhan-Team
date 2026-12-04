"""LoRA SFT trainer for PhytoSim AKM V4 (Qwen/Qwen3-0.6B, BF16, all-linear r=16, verified assistant-only loss masking)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/Qwen3-0.6B"


def encode_qwen3_sft_example(messages: list[dict[str, str]], tok: Any, max_len: int = 1024) -> dict[str, list[int]]:
    """Tokenize multi-turn ChatML with enable_thinking=False and strict assistant-only labels."""
    full_ids: list[int] = []
    full_labels: list[int] = []

    for i, msg in enumerate(messages):
        prefix_msgs = messages[:i]
        cur_msgs = messages[: i + 1]
        if msg["role"] != "assistant":
            continue
        # Prefix ending right after <|im_start|>assistant\n<think>\n\n</think>\n\n
        prompt_str = tok.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full_str = tok.apply_chat_template(cur_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        if not full_str.startswith(prompt_str):
            # Fallback for non-first turns where prefix_msgs already ended cleanly
            prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
            cur_ids = tok.encode(full_str, add_special_tokens=False)
        else:
            prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
            cur_ids = tok.encode(full_str, add_special_tokens=False)

        if len(full_ids) == 0:
            full_ids = list(cur_ids)
            ans_start = min(len(prompt_ids), len(cur_ids))
            full_labels = [-100] * ans_start + cur_ids[ans_start:]
        else:
            # Append new user+assistant segment cleanly without duplicating prior tokens
            prev_len = len(full_ids)
            if len(cur_ids) > prev_len:
                new_tokens = cur_ids[prev_len:]
                ans_start = max(prev_len, len(prompt_ids))
                new_labels = [
                    (-100 if (prev_len + k) < ans_start else tok_id)
                    for k, tok_id in enumerate(new_tokens)
                ]
                full_ids.extend(new_tokens)
                full_labels.extend(new_labels)

    full_ids = full_ids[:max_len]
    full_labels = full_labels[:max_len]
    return {"input_ids": full_ids, "labels": full_labels}


def verify_assistant_loss_masking(samples: list[dict[str, Any]], tok: Any, max_len: int = 1024) -> list[dict[str, Any]]:
    encoded = []
    empty_masks = 0
    for s in samples:
        item = encode_qwen3_sft_example(s["messages"], tok, max_len=max_len)
        n_sup = sum(1 for v in item["labels"] if v != -100)
        if n_sup < 1:
            empty_masks += 1
            continue
        encoded.append(item)
    assert len(encoded) > 0, "No valid assistant-masked training examples!"
    # Decode first 2 unmasked sequences to verify zero user prompt leakage into loss labels
    inspected = []
    for item in encoded[:2]:
        ans_toks = [tid for tid, lbl in zip(item["input_ids"], item["labels"]) if lbl != -100]
        inspected.append({"len": len(item["input_ids"]), "supervised_tokens": len(ans_toks), "supervised_text_preview": tok.decode(ans_toks)[:180]})
    print(f"MASK_AUDIT: valid={len(encoded)} empty_skipped={empty_masks} previews={json.dumps(inspected, ensure_ascii=False)}", flush=True)
    return encoded


def run_tiny_overfit_sanity(model: Any, tok: Any, encoded_sample: list[dict[str, list[int]]], device: torch.device) -> dict[str, Any]:
    """Overfit 4 short examples for 12 optimizer steps to confirm gradient flow, loss drop, and peak VRAM."""
    mini = encoded_sample[:4]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    losses = []
    t0 = time.perf_counter()
    tot_tok = 0
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        step_l = 0.0
        for it in mini:
            x = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
            y = torch.tensor([it["labels"]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=y).loss
            (loss / len(mini)).backward()
            step_l += float(loss.item()) / len(mini)
            tot_tok += len(it["input_ids"])
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        assert math.isfinite(gn), f"Non-finite gradient norm in sanity check: {gn}"
        opt.step()
        losses.append(round(step_l, 4))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    print(f"SANITY_OVERFIT: loss {losses[0]} -> {losses[-1]} | peak_vram={peak_mib} MiB | tok_s={tot_tok/dt:.1f}", flush=True)
    assert losses[-1] < losses[0], f"Sanity loss did not decrease: {losses}"
    return {"loss_start": losses[0], "loss_end": losses[-1], "peak_vram_mib": peak_mib, "tok_s": round(tot_tok / dt, 1)}


@torch.inference_mode()
def evaluate_val_loss(model: Any, val_encoded: list[dict[str, list[int]]], device: torch.device, limit: int = 120) -> float:
    was_train = model.training
    model.eval()
    losses = []
    for it in val_encoded[:limit]:
        x = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
        y = torch.tensor([it["labels"]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l = float(model(input_ids=x, labels=y).loss.item())
        if math.isfinite(l):
            losses.append(l)
    if was_train:
        model.train()
    return round(sum(losses) / max(1, len(losses)), 5)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-jsonl", type=Path, default=ROOT / "data/v4_prepared/pilot_train.jsonl")
    p.add_argument("--val-jsonl", type=Path, default=ROOT / "data/v4_prepared/val.jsonl")
    p.add_argument("--work", type=Path, default=ROOT / "runs/akm-v4/pilot_lora")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--eval-every-steps", type=int, default=25)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--sanity-only", action="store_true")
    p.add_argument("--merge-export", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    args.work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for LoRA training!"

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    train_raw = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_raw = [json.loads(ln) for ln in args.val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_enc = verify_assistant_loss_masking(train_raw, tok, max_len=args.max_len)
    val_enc = verify_assistant_loss_masking(val_raw, tok, max_len=args.max_len)

    if args.sanity_only:
        base_m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device)
        base_m.gradient_checkpointing_enable()
        base_m.enable_input_require_grads()
        lcfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, target_modules="all-linear", bias="none",
        )
        peft_m = get_peft_model(base_m, lcfg)
        peft_m.print_trainable_parameters()
        res = run_tiny_overfit_sanity(peft_m, tok, train_enc, device)
        (args.work / "sanity_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    base_m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.bfloat16, local_files_only=True).to(device)
    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()
    resume_pt = args.work / "resume_state.pt"
    last_ad = args.work / "last_adapter"
    if args.resume and resume_pt.exists() and last_ad.exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(base_m, str(last_ad), is_trainable=True).to(device)
    else:
        lcfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, target_modules="all-linear", bias="none",
        )
        model = get_peft_model(base_m, lcfg)
    model.print_trainable_parameters()

    total_micro = len(train_enc) * args.epochs
    planned_steps = (total_micro + args.accum - 1) // args.accum
    if args.max_steps > 0:
        planned_steps = min(planned_steps, args.max_steps)
    warmup = max(2, int(0.05 * planned_steps))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / warmup if s < warmup else max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, planned_steps - warmup))))),
    )

    start_ep, start_pos, opt_step, tokens_done = 0, 0, 0, 0
    if args.resume and resume_pt.exists() and last_ad.exists():
        st = torch.load(resume_pt, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep = int(st["epoch"])
        start_pos = int(st["pos"]) + 1
        opt_step = int(st["opt_step"])
        tokens_done = int(st["tokens_done"])
        val0 = float(st["val0"])
        best_val = float(st["best_val"])
        logs = list(st["logs"])
        print(f"RESUMED from step={opt_step}/{planned_steps} epoch={start_ep} pos={start_pos} best_val={best_val}", flush=True)
    else:
        val0 = evaluate_val_loss(model, val_enc, device)
        best_val = val0
        logs = [{"step": 0, "val_loss": val0}]
        print(f"START_VAL_LOSS: {val0} | train_examples={len(train_enc)} | planned_steps={planned_steps}", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    rng = random.Random(42)

    model.train()
    opt.zero_grad(set_to_none=True)
    micro_in_step = 0
    acc_loss = 0.0
    oom_events = 0
    nan_skips = 0

    for ep in range(args.epochs):
        order = list(range(len(train_enc)))
        rng.shuffle(order)
        if ep < start_ep:
            continue
        if args.max_steps > 0 and opt_step >= args.max_steps:
            break
        for pos, idx in enumerate(order):
            if ep == start_ep and pos < start_pos:
                continue
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            it = train_enc[idx]
            x = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
            y = torch.tensor([it["labels"]], dtype=torch.long, device=device)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=x, labels=y).loss
                (loss / args.accum).backward()
                acc_loss += float(loss.item()) / args.accum
                tokens_done += len(it["input_ids"])
                micro_in_step += 1
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower() and not isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                oom_events += 1
                torch.cuda.empty_cache()
                opt.zero_grad(set_to_none=True)
                micro_in_step = 0
                acc_loss = 0.0
                continue

            if micro_in_step == args.accum or (ep == args.epochs - 1 and idx == order[-1]):
                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                if not math.isfinite(gn):
                    nan_skips += 1
                    opt.zero_grad(set_to_none=True)
                else:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                sched.step()
                opt_step += 1
                micro_in_step = 0
                elapsed = time.perf_counter() - t0
                tok_s = tokens_done / max(elapsed, 1e-3)
                if opt_step % 5 == 0 or opt_step == planned_steps:
                    print(f"step {opt_step}/{planned_steps} | loss={acc_loss:.4f} | gn={gn:.3f} | lr={sched.get_last_lr()[0]:.2e} | tok_s={tok_s:.1f}", flush=True)
                rec = {"step": opt_step, "train_loss": round(acc_loss, 4), "grad_norm": round(gn, 3), "tok_s": round(tok_s, 1)}
                acc_loss = 0.0

                if opt_step % args.eval_every_steps == 0 or opt_step == planned_steps:
                    vl = evaluate_val_loss(model, val_enc, device)
                    rec["val_loss"] = vl
                    print(f"EVAL step {opt_step}: val_loss={vl} (best={best_val})", flush=True)
                    if vl <= best_val:
                        best_val = vl
                        model.save_pretrained(str(args.work / "best_adapter"))
                        tok.save_pretrained(str(args.work / "best_adapter"))
                    model.save_pretrained(str(last_ad))
                    logs.append(rec)
                    (args.work / "training_log.jsonl").write_text("\n".join(json.dumps(x) for x in logs) + "\n", encoding="utf-8")
                    torch.save({
                        "epoch": ep, "pos": pos, "opt_step": opt_step, "tokens_done": tokens_done,
                        "val0": val0, "best_val": best_val, "logs": logs,
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                    }, resume_pt)
                else:
                    logs.append(rec)

    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    summary = {
        "base_model": str(MODEL_DIR),
        "train_examples": len(train_enc),
        "val_examples": len(val_enc),
        "steps": opt_step,
        "epochs": args.epochs,
        "tokens_processed": tokens_done,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "avg_tok_s": round(tokens_done / max(time.perf_counter() - t0, 1e-3), 1),
        "peak_vram_mib": peak_mib,
        "start_val_loss": val0,
        "best_val_loss": best_val,
        "oom_events": oom_events,
        "nan_skips": nan_skips,
    }
    (args.work / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.work / "training_log.jsonl").write_text("\n".join(json.dumps(x) for x in logs) + "\n", encoding="utf-8")

    if args.merge_export and (args.work / "best_adapter").exists():
        # Merge LoRA adapter into standalone HF Safetensors checkpoint
        del model, opt
        torch.cuda.empty_cache()
        from peft import PeftModel
        base2 = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.bfloat16, local_files_only=True)
        merged = PeftModel.from_pretrained(base2, str(args.work / "best_adapter")).merge_and_unload()
        merged_dir = args.work / "merged_hf"
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tok.save_pretrained(str(merged_dir))
        print(f"MERGED_EXPORT: {merged_dir}", flush=True)

    print("LORA_DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
