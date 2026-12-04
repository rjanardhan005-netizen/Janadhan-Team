param([Parameter(Mandatory)][string]$Share,[Parameter(Mandatory)][string]$LockHash,
      [Parameter(Mandatory)][string]$Output,[switch]$Once)
$ErrorActionPreference='Stop'
$deadline=(Get-Date).AddHours(6)
do {
    try {
        foreach ($release in Get-ChildItem -LiteralPath $Share -Directory -Filter 'PhytoSim-*') {
            $receipt=Join-Path $release.FullName 'runs\DINO\vision\cuda-installation.json'
            if (!(Test-Path -LiteralPath $receipt)) {continue}
            $raw=Get-Content -LiteralPath $receipt -Raw
            $r=$raw | ConvertFrom-Json
            if ($r.host -eq 'DINO' -and $r.gpu -match 'RTX 3050' -and $r.cuda_nms_passed -eq $true -and
                $r.torch -eq '2.5.1+cu121' -and $r.torchvision -eq '0.20.1+cu121' -and $r.cuda -eq '12.1' -and
                $r.lock_sha256 -eq $LockHash) {
                New-Item -ItemType Directory -Force -Path (Split-Path $Output) | Out-Null
                $tmp="$Output.$PID.tmp"
                [IO.File]::WriteAllText($tmp,$raw)
                if (Test-Path $Output) {[IO.File]::Replace($tmp,$Output,"$Output.previous")} else {[IO.File]::Move($tmp,$Output)}
                Write-Output "Verified CUDA on DINO: $($r.gpu), driver $($r.driver)"
                return
            }
        }
    } catch { if ($Once) {throw} }
    if ($Once) {throw 'No matching DINO CUDA receipt available'}
    Start-Sleep -Seconds 15
} while ((Get-Date) -lt $deadline)
throw 'Timed out waiting for DINO CUDA receipt'
