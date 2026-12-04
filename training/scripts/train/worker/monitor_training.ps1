param([string]$Run='\\10.207.221.100\PhytoSim\PhytoSim-Bench-02\runs\DINO\vision',[switch]$Once)
do {
    foreach ($file in 'job-state.json','status.json','progress.json','probe.json') {
        $path=Join-Path $Run $file
        if (Test-Path -LiteralPath $path -ErrorAction SilentlyContinue) {
            try {Get-Content -LiteralPath $path -Raw -ErrorAction Stop} catch {Write-Warning $_}
        }
    }
    if (!$Once) {Start-Sleep -Seconds 10}
} while (!$Once)
