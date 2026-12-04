"""Build & fast-hash-seal PhytoSim-PaperCVDDM-01 (reuses DINO verified CUDA env, batch-32 bench, 100ep/pat=10)."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "runs/packages/PhytoSim-PaperCVDDM-01")
    args = p.parse_args()

    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    snap = dest / "snapshot"
    snap.mkdir(parents=True, exist_ok=True)

    tax_src = ROOT / "data/manifests/taxonomy.json"
    shutil.copy2(tax_src, snap / "vision.taxonomy.json")

    manifests = [ROOT / f"data/manifests/images_{s}.csv" for s in ("train", "val", "test")]
    seen = 0
    v_jsonl = snap / "vision.jsonl"
    tmp_jsonl = v_jsonl.with_suffix(".tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as out:
        for split, csv_path in zip(("train", "val", "test"), manifests):
            with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    src_img = (ROOT / row["image"]).resolve(strict=True)
                    rel = src_img.relative_to((ROOT / "data/processed/images").resolve())
                    dst_img = snap / "images" / rel
                    link_or_copy(src_img, dst_img)
                    row_out = {
                        "id": row["id"],
                        "split": split,
                        "group": row["dup_group_id"],
                        "crop": row["crop"],
                        "disease": row["disease"],
                        "image": (Path("images") / rel).as_posix(),
                        "severity": row.get("severity") or None,
                        "severity_kind": row.get("severity_kind") or None,
                        "severity_source": row.get("severity_source") or None,
                        "processed_sha256": row.get("processed_sha256"),
                    }
                    out.write(json.dumps(row_out) + "\n")
                    seen += 1
    os.replace(tmp_jsonl, v_jsonl)

    for fn in ("efficientnet_b3_rwightman-b3899882.pth", "efficientnet_b0_rwightman-7f5810bc.pth"):
        sp = ROOT / "data/pretrained" / fn
        if sp.exists():
            dp = dest / "pretrained" / fn
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dp)

    for pattern in (
        "requirements.txt",
        "configs/paper_v2.json",
        "src/phytosim/*.py",
        "src/phytosim_v2/*.py",
        "scripts/train_v2/*.py",
        "scripts/train/check_cuda.py",
        "scripts/train/repair_offline_install.py",
        "scripts/train/worker/*.ps1",
    ):
        for src in ROOT.glob(pattern):
            rel = src.relative_to(ROOT)
            dst = dest / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # Self-contained DINO launcher that REUSES existing CUDA venv, probes effective_batch=32, runs 100ep/patience=10 w/ live telemetry
    launcher = dest / "scripts/train/worker/train_paper_cvddm.ps1"
    launcher.write_text(
        "param([string]$PythonExe)\n"
        "$ErrorActionPreference = 'Stop'\n"
        "$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\\..\\..')).Path\n"
        "Set-Location -LiteralPath $ProjectRoot\n"
        "# 1. Locate verified CUDA Python without redownloading PyTorch\n"
        "$candidates = @()\n"
        "if ($PythonExe) { $candidates += $PythonExe }\n"
        "if ($env:PHYTOSIM_DINO_PY) { $candidates += $env:PHYTOSIM_DINO_PY }\n"
        "$candidates += (Join-Path $ProjectRoot '.venv\\Scripts\\python.exe')\n"
        "$workerParent = Split-Path $ProjectRoot -Parent\n"
        "if (Test-Path $workerParent) {\n"
        "    Get-ChildItem -LiteralPath $workerParent -Directory -Filter 'PhytoSim-*' | Sort-Object LastWriteTime -Descending | ForEach-Object {\n"
        "        $candidates += (Join-Path $_.FullName '.venv\\Scripts\\python.exe')\n"
        "    }\n"
        "}\n"
        "$Py = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1\n"
        "if (!$Py) { throw 'No existing DINO Python .venv found. Pass -PythonExe <path_to_python.exe>' }\n"
        "Write-Output \"Reusing verified DINO Python: $Py\"\n"
        "& $Py -c \"import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('CUDA:', torch.cuda.get_device_name(0), torch.__version__)\"\n"
        "if ($LASTEXITCODE -ne 0) { throw 'CUDA check failed on DINO Python' }\n"
        "# 2. Verify SHA256 inventory before training\n"
        "Write-Output 'Verifying SHA256.json inventory...'\n"
        "& $Py -c \"import json, hashlib, concurrent.futures, pathlib; root=pathlib.Path('.'); idx=json.loads(pathlib.Path('SHA256.json').read_text()); chk=lambda kv: kv[0] if hashlib.file_digest((root/kv[0]).open('rb'),'sha256').hexdigest()!=kv[1] else None; bad=[r for r in concurrent.futures.ThreadPoolExecutor(8).map(chk, idx.items()) if r]; assert not bad, f'Hash mismatch: {bad[:5]}'; print(f'ALL {len(idx)} SHA-256 CHECKSUMS VERIFIED')\"\n"
        "if ($LASTEXITCODE -ne 0) { throw 'SHA256 verification failed' }\n"
        "# 3. Benchmark effective batch = 32 on RTX 3050 if not already probed\n"
        "$Work = Join-Path $ProjectRoot \"runs\\$env:COMPUTERNAME\\vision\"\n"
        "New-Item -ItemType Directory -Force -Path $Work | Out-Null\n"
        "$Probe = Join-Path $Work 'probe_paper_v2.json'\n"
        "if (!(Test-Path -LiteralPath $Probe)) {\n"
        "    & $Py 'scripts/train_v2/bench_cvddm_v2.py' --config 'configs/paper_v2.json' --output $Probe\n"
        "    if ($LASTEXITCODE -ne 0) { throw 'Batch-32 GPU benchmark failed' }\n"
        "}\n"
        "# 4. Background 5s live GPU telemetry + launch 100-epoch PaperCVDDM training with checkpoint recovery\n"
        "$telJob = Start-Job -ScriptBlock { param($w) while ($true) { try { $g=(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits).Trim(); if ($g) { @{time=[DateTimeOffset]::UtcNow.ToUnixTimeSeconds(); gpu_csv=$g} | ConvertTo-Json -Compress | Add-Content -LiteralPath (Join-Path $w 'telemetry.jsonl') } } catch {}; Start-Sleep -Seconds 5 } } -ArgumentList $Work\n"
        "try {\n"
        "    & $Py 'scripts/train_v2/train_cvddm_v2.py' --config 'configs/paper_v2.json' --snapshot 'snapshot' --work $Work --probe $Probe --resume 2>&1 | Tee-Object -FilePath (Join-Path $Work 'training.log') -Append\n"
        "    if ($LASTEXITCODE -ne 0) { throw \"train_cvddm_v2 exited with $LASTEXITCODE\" }\n"
        "} finally {\n"
        "    Stop-Job $telJob -ErrorAction SilentlyContinue; Remove-Job $telJob -ErrorAction SilentlyContinue\n"
        "}\n",
        encoding="utf-8",
    )

    (snap / "validation.json").write_text(json.dumps({
        "kind": "paper_v2_final",
        "images": seen,
        "taxonomy_sha256": file_sha256(tax_src),
        "vision_jsonl_sha256": file_sha256(v_jsonl),
    }, indent=2), encoding="utf-8")

    files = [p for p in sorted(dest.rglob("*")) if p.is_file() and p.name != "SHA256.json"]
    print(f"Linked {seen:,} images; hashing {len(files):,} payload files across 8 threads...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        digests = list(ex.map(file_sha256, files))
    index = {p.relative_to(dest).as_posix(): h for p, h in zip(files, digests)}
    (dest / "SHA256.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"PACKAGED PhytoSim-PaperCVDDM-01: {seen:,} images, {len(index):,} SHA256-indexed files, SHA256(SHA256.json)={file_sha256(dest / 'SHA256.json')}", flush=True)


if __name__ == "__main__":
    main()
