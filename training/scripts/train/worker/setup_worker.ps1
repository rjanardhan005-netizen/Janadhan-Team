param([string]$ReleaseRoot, [string]$Wheelhouse)
if (!$ReleaseRoot) {$ReleaseRoot=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path}
. (Join-Path $ReleaseRoot 'scripts\train\worker\common.ps1')
Confirm-Payload
Set-Location -LiteralPath $ProjectRoot
if (!(Test-Path -LiteralPath $Py)) {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    $found = $false
    if ($launcher) { & $launcher.Source -3.11 -V; $found = $LASTEXITCODE -eq 0 }
    if (!$found) {
        Invoke-Checked 'winget.exe' @('install','--id','Python.Python.3.11','--exact','--scope','user','--accept-package-agreements','--accept-source-agreements')
        $interpreter = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'
        Invoke-Checked $interpreter @('-m','venv','.venv')
    } else { Invoke-Checked $launcher.Source @('-3.11','-m','venv','.venv') }
}
if (!$Wheelhouse -and (Test-Path (Join-Path $ProjectRoot 'wheelhouse\requirements.lock'))) {
    $Wheelhouse=Join-Path $ProjectRoot 'wheelhouse'
}
if ($Wheelhouse) {
    $Wheelhouse=(Resolve-Path -LiteralPath $Wheelhouse).Path
    $index=Get-Content -Raw -LiteralPath (Join-Path $Wheelhouse 'SHA256.json') | ConvertFrom-Json
    foreach ($entry in $index.PSObject.Properties) {
        if ([IO.Path]::GetFileName($entry.Name) -ne $entry.Name) {throw 'Unexpected wheelhouse path'}
        $file=Join-Path $Wheelhouse $entry.Name
        if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $entry.Value) {throw "Incomplete or changed wheelhouse file: $file"}
    }
    Invoke-Checked $Py @('-m','pip','--isolated','--disable-pip-version-check','install','--no-index','--only-binary=:all:','--require-hashes','--find-links',$Wheelhouse,'-r',(Join-Path $Wheelhouse 'requirements.lock'))
    $repair=Join-Path $PSScriptRoot 'repair_offline_install.py'
    if (!(Test-Path $repair)) {$repair=Join-Path $ProjectRoot 'scripts/train/repair_offline_install.py'}
    Invoke-Checked $Py @($repair,$Wheelhouse)
} else {
    Invoke-Checked $Py @('-m','pip','install','--timeout','180','--retries','10','-r','requirements.txt')
}
Invoke-Checked $Py @('-m','pip','check')
$checker=Join-Path $PSScriptRoot 'check_cuda.py'
if (!(Test-Path $checker)) {$checker=Join-Path $ProjectRoot 'scripts/train/check_cuda.py'}
if ($Wheelhouse) {
    $receipt=Join-Path $ProjectRoot "runs\$([Environment]::MachineName)\vision\cuda-installation.json"
    Invoke-Checked $Py @($checker,'--receipt',$receipt,'--lock',(Join-Path $Wheelhouse 'requirements.lock'))
    Write-Output "CUDA verification saved to $receipt"
} else {Invoke-Checked $Py @($checker)}
& (Join-Path $ProjectRoot 'scripts/train/worker/benchmark_worker.ps1')
