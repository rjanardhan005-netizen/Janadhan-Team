param([Parameter(Mandatory)][string]$Package,[string]$Destination='\\10.207.221.100\PhytoSim')
$ErrorActionPreference='Stop'
$src = (Resolve-Path -LiteralPath $Package).Path
$dst = Join-Path $Destination (Split-Path $src -Leaf)
$index = Join-Path $src 'SHA256.json'
if (!(Test-Path $index)) {throw 'Missing completed package inventory'}
if ((Test-Path "$dst\SHA256.json") -and (Get-FileHash "$dst\SHA256.json").Hash -ne (Get-FileHash $index).Hash) {throw 'Destination release already has different contents'}
& robocopy $src $dst /E /Z /R:2 /W:3 /MT:4 /XJ /NFL /NDL /NP /XD .venv runs
if ($LASTEXITCODE -ge 8) {throw "Robocopy failed with $LASTEXITCODE"}
if ((Get-FileHash "$dst\SHA256.json").Hash -ne (Get-FileHash $index).Hash) {throw 'Destination inventory mismatch'}
$inventory = Get-Content $index -Raw | ConvertFrom-Json
foreach ($item in $inventory.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath (Join-Path $dst $item.Name)).Hash -ne $item.Value) {throw "Destination hash mismatch for $($item.Name)"}
}
Write-Output "Verified $dst"
if ($Destination.StartsWith('\\')) {
    $release = Split-Path $src -Leaf
    $controller = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
    $collector = Join-Path $PSScriptRoot 'export_results.ps1'
    $remote = Join-Path $dst 'runs\DINO\vision'
    $local = Join-Path $controller "runs\received\DINO\$release"
    New-Item -ItemType Directory -Force -Path $local | Out-Null
    $shellExe = (Get-Process -Id $PID).Path
    Start-Process -WindowStyle Hidden -FilePath $shellExe -ArgumentList @('-NoProfile','-File', ('"'+$collector+'"'),'-Watch','-Remote',('"'+$remote+'"'),'-Destination',('"'+$local+'"'))
    Write-Output "Result synchronization started for $local"
}
