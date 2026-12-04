"""Build lightweight DINO deployment package PhytoSim-Baselines-01 (no images, reuses PaperCVDDM-01 & Bench-02 .venv)."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_registry import PAPER_BASELINES_8  # noqa: E402


def file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "runs/packages/PhytoSim-Baselines-01")
    args = p.parse_args()

    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Pretrained ImageNet weights for all 8 Table-06 baselines
    for spec in PAPER_BASELINES_8:
        sp = ROOT / "data/pretrained" / spec.weight_filename
        if not sp.exists():
            raise FileNotFoundError(f"Missing required offline ImageNet weights: {sp}")
        dp = dest / "pretrained" / spec.weight_filename
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, dp)

    # 2. Bundle offline dashboard/telemetry wheels (rich, psutil) so DINO needs zero internet
    wheels_src = ROOT / "data/wheels_dashboard"
    if wheels_src.exists():
        for whl in sorted(wheels_src.glob("*.whl")):
            dp = dest / "wheels" / whl.name
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(whl, dp)

    # 3. Required code & config files ONLY (no images, no datasets, no AKM checkpoints)
    patterns = (
        "configs/paper_v2.json",
        "src/phytosim_v2/__init__.py",
        "src/phytosim_v2/augmentations.py",
        "src/phytosim_v2/losses.py",
        "src/phytosim_v2/cvddm.py",
        "src/phytosim_v2/metrics_and_tracks.py",
        "scripts/train_v2/akm_dashboard.py",
        "scripts/train_v2/baseline_registry.py",
        "scripts/train_v2/baseline_dashboard.py",
        "scripts/train_v2/train_cvddm_v2.py",
        "scripts/train_v2/train_baselines_dino.py",
    )
    for rel_str in patterns:
        src = ROOT / rel_str
        if not src.exists():
            raise FileNotFoundError(f"Missing required package file: {src}")
        dst = dest / rel_str
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # 3. DINO sequential launcher + automatic resume + dependency/weight verification
    launcher = dest / "scripts/train/worker/train_baselines.ps1"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.write_text(
        "param(\n"
        "    [int]$Epochs = 5,\n"
        "    [int]$Patience = 5,\n"
        "    [string]$Snapshot = 'C:\\PhytoSim_Worker\\PhytoSim-PaperCVDDM-01\\snapshot',\n"
        "    [string]$PythonExe = 'C:\\PhytoSim_Worker\\PhytoSim-Bench-02\\.venv\\Scripts\\python.exe',\n"
        "    [string[]]$Models,\n"
        "    [switch]$NoDashboard\n"
        ")\n"
        "$ErrorActionPreference = 'Stop'\n"
        "$PkgRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\\..\\..')).Path\n"
        "Set-Location -LiteralPath $PkgRoot\n"
        "if (!(Test-Path -LiteralPath $PythonExe)) {\n"
        "    $alt = Get-ChildItem -LiteralPath (Split-Path $PkgRoot -Parent) -Directory -Filter 'PhytoSim-*' | ForEach-Object { Join-Path $_.FullName '.venv\\Scripts\\python.exe' } | Where-Object { Test-Path $_ } | Select-Object -First 1\n"
        "    if ($alt) { $PythonExe = $alt } else { throw \"Python .venv not found: $PythonExe\" }\n"
        "}\n"
        "if (!(Test-Path -LiteralPath (Join-Path $Snapshot 'vision.jsonl'))) {\n"
        "    throw \"Existing vision_v3 snapshot not found at $Snapshot\"\n"
        "}\n"
        "Write-Output \"Using verified DINO Python: $PythonExe\"\n"
        "Write-Output \"Reusing existing vision_v3 snapshot: $Snapshot\"\n"
        "& $PythonExe -c \"import rich, psutil\" 2>$null\n"
        "if ($LASTEXITCODE -ne 0) {\n"
        "    Write-Output 'Installing rich & psutil offline from bundled wheels...'\n"
        "    & $PythonExe -m pip install --no-index --find-links (Join-Path $PkgRoot 'wheels') rich psutil\n"
        "    if ($LASTEXITCODE -ne 0) { throw 'Offline rich/psutil wheel install failed on DINO' }\n"
        "}\n"
        "& $PythonExe -c \"import torch, torchvision, PIL, numpy, rich, psutil; assert torch.cuda.is_available(), 'CUDA unavailable'; print('CUDA:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__)\"\n"
        "if ($LASTEXITCODE -ne 0) { throw 'Dependency/CUDA verification failed on DINO' }\n"
        "Write-Output 'Verifying SHA256.json inventory & offline ImageNet weights...'\n"
        "& $PythonExe -c \"import json, hashlib, concurrent.futures, pathlib; root=pathlib.Path('.'); idx=json.loads(pathlib.Path('SHA256.json').read_text()); chk=lambda kv: kv[0] if hashlib.file_digest((root/kv[0]).open('rb'),'sha256').hexdigest()!=kv[1] else None; bad=[r for r in concurrent.futures.ThreadPoolExecutor(8).map(chk, idx.items()) if r]; assert not bad, f'Hash mismatch: {bad[:5]}'; print(f'ALL {len(idx)} SHA-256 CHECKSUMS VERIFIED')\"\n"
        "if ($LASTEXITCODE -ne 0) { throw 'SHA256 verification failed' }\n"
        "$Work = Join-Path $PkgRoot 'runs\\DINO\\baselines'\n"
        "New-Item -ItemType Directory -Force -Path $Work | Out-Null\n"
        "$cli = @('-u', 'scripts/train_v2/train_baselines_dino.py', '--work', $Work, '--snapshot', $Snapshot, '--pretrained-dir', (Join-Path $PkgRoot 'pretrained'), '--epochs', $Epochs, '--patience', $Patience)\n"
        "if ($Models -and $Models.Count -gt 0) { $cli += '--models'; $cli += $Models }\n"
        "if ($NoDashboard) { $cli += '--no-dashboard' }\n"
        "& $PythonExe @cli\n"
        "if ($LASTEXITCODE -ne 0) { throw \"train_baselines_dino exited with $LASTEXITCODE\" }\n",
        encoding="utf-8",
    )

    monitor = dest / "scripts/train/worker/monitor_baselines.ps1"
    monitor.write_text(
        "param([string]$PythonExe = 'C:\\PhytoSim_Worker\\PhytoSim-Bench-02\\.venv\\Scripts\\python.exe')\n"
        "$PkgRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\\..\\..')).Path\n"
        "Set-Location -LiteralPath $PkgRoot\n"
        "& $PythonExe 'scripts/train_v2/baseline_dashboard.py' --work (Join-Path $PkgRoot 'runs\\DINO\\baselines')\n",
        encoding="utf-8",
    )

    files = [p for p in sorted(dest.rglob("*")) if p.is_file() and p.name != "SHA256.json"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        digests = list(ex.map(file_sha256, files))
    index = {p.relative_to(dest).as_posix(): h for p, h in zip(files, digests)}
    (dest / "SHA256.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    total_mb = sum(f.stat().st_size for f in files) / (1024 ** 2)
    print(
        f"PACKAGED PhytoSim-Baselines-01: {len(index)} files ({total_mb:.1f} MB), "
        f"SHA256(SHA256.json)={file_sha256(dest / 'SHA256.json')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
