param([string]$ReleaseRoot)
$ErrorActionPreference='Stop'
if (!$ReleaseRoot) {
    $parent=Split-Path $PSScriptRoot -Parent
    $installed=@(Get-ChildItem -LiteralPath $parent -Directory -Filter 'PhytoSim-*' |
        Where-Object { (Test-Path (Join-Path $_.FullName '.venv\Scripts\python.exe')) -and
                       (Test-Path (Join-Path $_.FullName 'scripts\train\worker\common.ps1')) } |
        Sort-Object Name -Descending)
    if (!$installed.Count) {throw 'Expected an existing worker release with a Python virtual environment. Pass -ReleaseRoot with its path.'}
    $ReleaseRoot=$installed[0].FullName
}
$py=Join-Path $ReleaseRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $py)) {throw 'Existing worker Python environment missing'}
$runtime = & $py -c 'import platform, sysconfig; print(platform.python_version(), sysconfig.get_platform())'
if ($LASTEXITCODE -ne 0 -or $runtime -notmatch '^3\.11\.\d+ win-amd64$') {throw "Worker requires Windows x64 Python 3.11; detected $runtime"}
Write-Output "Resuming $ReleaseRoot"
& (Join-Path $PSScriptRoot 'setup_worker.ps1') -ReleaseRoot $ReleaseRoot -Wheelhouse (Join-Path $PSScriptRoot 'wheelhouse')
