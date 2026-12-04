"""Assemble a completely standalone, transferable PhytoSim-AKM-V4 release package."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main() -> None:
    p = argparse.ArgumentParser(description="Package standalone PhytoSim-AKM-V4 distribution")
    p.add_argument("--source-run", type=Path, default=ROOT / "runs/akm-v4/full_lora")
    p.add_argument("--dest", type=Path, default=ROOT / "PhytoSim-AKM-V4")
    args = p.parse_args()

    src_run = args.source_run if args.source_run.is_absolute() else (ROOT / args.source_run)
    merged_src = src_run / "merged_hf"
    adapter_src = src_run / "best_adapter"
    if not merged_src.exists():
        raise FileNotFoundError(f"Merged HF model not found at {merged_src}")

    dest = args.dest if args.dest.is_absolute() else (ROOT / args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Model artifacts (merged standalone weights + LoRA adapter backup)
    copy_tree(merged_src, dest / "models" / "akm-v4-merged")
    if adapter_src.exists():
        copy_tree(adapter_src, dest / "models" / "akm-v4-lora-adapter")

    # 2. Offline RAG v4 index & offline BGE-small-en-v1.5 embedder
    copy_tree(ROOT / "data" / "rag_v4", dest / "data" / "rag_v4")
    copy_tree(ROOT / "data" / "rag" / "models" / "bge-small-en-v1.5", dest / "data" / "rag" / "models" / "bge-small-en-v1.5")

    # 3. Minimal Python packages (phytosim_v4 + phytosim_v2 + bge_embedder)
    for mod in ("__init__.py", "rag_v4.py", "controller.py"):
        out_p = dest / "src" / "phytosim_v4" / mod
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "src" / "phytosim_v4" / mod, out_p)

    for mod in ("__init__.py", "dpsm.py", "mcce.py"):
        out_p = dest / "src" / "phytosim_v2" / mod
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "src" / "phytosim_v2" / mod, out_p)

    (dest / "scripts" / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "scripts" / "data" / "bge_embedder.py", dest / "scripts" / "data" / "bge_embedder.py")

    # 4. Standalone CLI script rooted at this folder (zero external repo deps)
    cli_src = '''"""Standalone offline CLI for PhytoSim AKM V4 (transferable distribution)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT / "src"))

from phytosim_v4.controller import PhytoSimController
from phytosim_v4.rag_v4 import RagV4Retriever


def main() -> None:
    p = argparse.ArgumentParser(description="PhytoSim AKM V4 Standalone Offline CLI")
    p.add_argument("--model-dir", type=Path, default=PKG_ROOT / "models" / "akm-v4-merged")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--query", type=str, default=None, help="Single query mode (outputs JSON)")
    p.add_argument("--crop", type=str, default=None)
    p.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args()

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    dev = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(args.model_dir), torch_dtype=dtype, local_files_only=True).to(dev)
    model.eval()

    @torch.inference_mode()
    def gen_fn(messages: list[dict[str, str]], max_new: int = 256) -> str:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(prompt, return_tensors="pt").to(dev)
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    ret = RagV4Retriever(
        db_path=PKG_ROOT / "data" / "rag_v4" / "knowledge.sqlite",
        faiss_path=PKG_ROOT / "data" / "rag_v4" / "faiss_384.index",
        bge_dir=PKG_ROOT / "data" / "rag" / "models" / "bge-small-en-v1.5",
    )
    ctrl = PhytoSimController(ret, gen_fn)
    try:
        if args.query:
            res = ctrl.handle(args.query, crop=args.crop, max_new_tokens=args.max_tokens)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return
        history: list[dict[str, str]] = []
        print(f"PhytoSim AKM V4 loaded on {dev} (offline). Type 'exit' or 'reset'.")
        while True:
            q = input("\\nYou> ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                break
            if q.lower() == "reset":
                history.clear()
                print("Cleared.")
                continue
            res = ctrl.handle(q, history=history, crop=args.crop, max_new_tokens=args.max_tokens)
            print(f"\\nPhytoSim AKM V4 [{res['route']} | {res['component']}]>\\n{res['answer']}")
            history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": res["answer"]}])
    finally:
        ret.close()


if __name__ == "__main__":
    main()
'''
    (dest / "phytosim_cli.py").write_text(cli_src, encoding="utf-8")

    # 5. Reproducible requirements, one-command PowerShell runner & documentation
    reqs = "\n".join([
        "torch>=2.4.0",
        "transformers==4.57.6",
        "peft>=0.15.0",
        "safetensors>=0.4.5",
        "accelerate>=1.0.0",
        "faiss-cpu>=1.9.0",
        "rank-bm25>=0.2.2",
        "numpy>=1.26.0,<3.0.0",
        "scipy>=1.11.0",
    ]) + "\n"
    (dest / "requirements.txt").write_text(reqs, encoding="utf-8")

    ps1 = r'''param(
    [string]$Query = "What causes early blight in tomato plants?",
    [string]$Device = "auto"
)
$ErrorActionPreference = "Stop"
if (!(Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}
.\.venv\Scripts\python.exe phytosim_cli.py --device $Device --query $Query
'''
    (dest / "setup_and_run.ps1").write_text(ps1, encoding="utf-8")

    notices = """# Third-Party Notices & Model Attribution

- **Foundation Model:** `Qwen/Qwen3-0.6B` (Alibaba Qwen Team), fine-tuned via LoRA by Janardhan-Team for PhytoSim AKM V4. Not trained from scratch.
- **Dense Embedding Model:** `BAAI/bge-small-en-v1.5` (BAAI, MIT License), bundled offline for local FAISS dense retrieval.
- **Agricultural Knowledge Base (`data/rag_v4/`):** Derived strictly from open-access and public agricultural sources including PlantExpertVQA (`CC-BY-4.0`), AgMMU_v1 / USDA Cooperative Extension, msu-ceco/agxqa_v1 (`MIT`), Europe PMC open-access plant-pathology articles, CGIAR IRRI Rice Knowledge Bank, ICAR/Extension guides, and Zenodo field-trial datasets (`CC-BY-4.0` / `CC0`).
- **LM Studio GGUF Compatibility:** Convert `models/akm-v4-merged/` using `llama.cpp`:
  `python convert_hf_to_gguf.py models/akm-v4-merged --outfile phytosim-akm-v4-f16.gguf --outtype f16`
  and quantize to `Q8_0` (`llama-quantize phytosim-akm-v4-f16.gguf phytosim-akm-v4-q8_0.gguf Q8_0`), or import directly into LM Studio.
"""
    (dest / "THIRD_PARTY_NOTICES.md").write_text(notices, encoding="utf-8")

    for fname in ("MODEL_CARD.md",):
        src_doc = ROOT / fname
        if src_doc.exists():
            shutil.copy2(src_doc, dest / fname)

    readme = """# PhytoSim AKM V4 — Standalone Offline Package

This directory is self-contained and runs **100% offline** with zero reliance on the parent PhytoSim development repository.

## Quick Start (PowerShell)

```powershell
# Interactive chat
python phytosim_cli.py

# Single deterministic offline query
python phytosim_cli.py --query "What causes early blight in tomato plants?"

# Fresh environment setup + query verification
.\\setup_and_run.ps1
```
"""
    (dest / "README.md").write_text(readme, encoding="utf-8")
    print(f"PACKAGED_PORTABLE_RELEASE: {dest} (from {src_run})")


if __name__ == "__main__":
    main()
