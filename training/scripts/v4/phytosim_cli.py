"""Offline interactive & batch CLI for PhytoSim AKM V4 (Qwen3-0.6B + LoRA + Hybrid RRF RAG + Python Controller)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phytosim_v4.controller import PhytoSimController  # noqa: E402
from phytosim_v4.rag_v4 import RagV4Retriever  # noqa: E402

DEFAULT_MODEL = ROOT / "models/Qwen3-0.6B"
DEFAULT_ADAPTER = ROOT / "runs/akm-v4/pilot_lora/best_adapter"


def build_runtime(model_dir: Path, adapter_dir: Path | None) -> tuple[PhytoSimController, RagV4Retriever, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=dtype, local_files_only=True).to(device)
    active_name = "Qwen3-0.6B (Base) + PhytoSim RAG/Controller"
    if adapter_dir and adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
        active_name = f"PhytoSim AKM V4 ({adapter_dir.parent.name})"
    else:
        model = base
    model.eval()

    @torch.inference_mode()
    def gen_fn(messages: list[dict[str, str]], max_new: int = 280) -> str:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(prompt, return_tensors="pt").to(device)
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    ret = RagV4Retriever()
    return PhytoSimController(ret, gen_fn), ret, active_name


def main() -> None:
    p = argparse.ArgumentParser(description="PhytoSim AKM V4 Offline Agricultural CLI")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--query", type=str, default=None, help="Run a single query and exit")
    p.add_argument("--crop", type=str, default=None)
    args = p.parse_args()

    ctrl, ret, active_name = build_runtime(args.model_dir, args.adapter_dir)
    print(f"Loaded {active_name} (offline)", flush=True)
    try:
        if args.query:
            res = ctrl.handle(args.query, crop=args.crop)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return
        history: list[dict[str, str]] = []
        print("Type 'exit' to quit, 'reset' to clear history.")
        while True:
            q = input("\nYou> ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                break
            if q.lower() == "reset":
                history.clear()
                print("Conversation cleared.")
                continue
            res = ctrl.handle(q, history=history, crop=args.crop)
            print(f"\nPhytoSim AKM V4 [{res['route']} | {res['component']}]>\n{res['answer']}")
            history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": res["answer"]}])
    finally:
        ret.close()


if __name__ == "__main__":
    main()
