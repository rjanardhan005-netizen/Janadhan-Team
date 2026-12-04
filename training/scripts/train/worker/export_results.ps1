param([string]$Remote='\\10.207.221.100\PhytoSim\PhytoSim-Bench-02\runs\DINO\vision',
      [string]$Destination, [switch]$Watch)
. "$PSScriptRoot\common.ps1"
if (!$Destination) {$Destination=Join-Path $ProjectRoot 'runs\received\DINO\benchmark-01'}
if ($Watch) {
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    $lockPath = Join-Path $Destination 'collector.lock'
    try { $collectorLock = [IO.File]::Open($lockPath,'OpenOrCreate','ReadWrite','None') }
    catch [IO.IOException] {return}
}
do {
    try {
        if (!(Test-Path -LiteralPath $Remote -ErrorAction Stop)) {throw "Worker run unavailable: $Remote"}
        foreach ($name in @('status.json','progress.json','job-state.json','probe.json','hardware.json','telemetry.jsonl','training.log','selected.json','evaluation\evaluation.json','evaluation\calibration.json','evaluation\confusion.csv','evaluation\gradcam-first-test.png','vision-run\metrics.jsonl','vision-run\eval-test.json','vision-run\best.pt','vision-run\last.pt')) {
            $from = Join-Path $Remote $name
            if (!(Test-Path -LiteralPath $from -ErrorAction Stop)) {continue}
            $to = Join-Path $Destination $name
            New-Item -ItemType Directory -Force -Path (Split-Path $to) | Out-Null
            $src = Get-Item -LiteralPath $from
            if (Test-Path -LiteralPath $to) {
                $old=Get-Item -LiteralPath $to
                if ($old.Length -eq $src.Length -and $old.LastWriteTimeUtc -eq $src.LastWriteTimeUtc) {continue}
            }
            $tmp = "$to.partial"
            Copy-Item -LiteralPath $from -Destination $tmp -Force
            if ((Get-FileHash -LiteralPath $tmp).Hash -ne (Get-FileHash -LiteralPath $from).Hash) {throw "Changed during copy: $name"}
            if (Test-Path -LiteralPath $to) {[IO.File]::Replace($tmp,$to,"$to.previous")} else {[IO.File]::Move($tmp,$to)}
            [IO.File]::SetLastWriteTimeUtc($to,$src.LastWriteTimeUtc)
        }
    } catch {
        if (!$Watch) {throw}
        Write-Warning $_
    }
    if ($Watch) {Start-Sleep -Seconds 15}
} while ($Watch)
