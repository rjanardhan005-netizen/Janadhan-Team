"""Package lightweight SFT v2 workspace (scripts, configs, sft_v2 JSONLs, tokenizer) for second-laptop portability."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "runs/packages/PhytoSim-SFT-v2-01")
    args = p.parse_args()

    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    rels = [
        "configs/paper_v2.json",
        "src/phytosim_v2/__init__.py",
        "src/phytosim_v2/akm_encdec.py",
        "src/phytosim_v2/metrics_and_tracks.py",
        "scripts/train_v2/train_sft_v2.py",
        "scripts/train_v2/eval_sft_v2.py",
        "runs/akm-paper-v2/tokenizer_v3_16384.json",
        "data/processed/sft_v2/sft_train.jsonl",
        "data/processed/sft_v2/sft_val.jsonl",
        "data/processed/sft_v2/sft_eval.jsonl",
        "data/processed/sft_v2/sft_v2_stats.json",
    ]
    index = {}
    for rel in rels:
        src = ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing SFT v2 artifact: {src}")
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        with dst.open("rb") as fh:
            index[rel] = hashlib.file_digest(fh, "sha256").hexdigest()
    (dest / "SHA256.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"PACKAGED PhytoSim-SFT-v2-01: {len(index)} files", flush=True)


if __name__ == "__main__":
    main()
