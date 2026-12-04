param([string]$Bundle)
$ErrorActionPreference='Stop'
if (!$Bundle) {$Bundle=Join-Path (Resolve-Path "$PSScriptRoot\..\..\..").Path 'runs\offline-cu121'}
$Bundle=(Resolve-Path -LiteralPath $Bundle).Path
$wheels=Join-Path $Bundle 'wheelhouse'
$wheelIndex=Join-Path $wheels 'SHA256.json'
$list=Get-Content -LiteralPath $wheelIndex -Raw | ConvertFrom-Json
$files=[ordered]@{}
foreach ($entry in $list.PSObject.Properties) {
    if ([IO.Path]::GetFileName($entry.Name) -ne $entry.Name) {throw 'Invalid filename'}
    if ((Get-FileHash -LiteralPath (Join-Path $wheels $entry.Name)).Hash -ne $entry.Value) {throw "Wheelhouse verification failed for $($entry.Name)"}
    $files["wheelhouse/$($entry.Name)"]=$entry.Value
}
$files['wheelhouse/SHA256.json']=(Get-FileHash $wheelIndex).Hash
foreach ($source in @("$PSScriptRoot\setup_worker.ps1","$PSScriptRoot\resume_worker.ps1","$PSScriptRoot\..\check_cuda.py","$PSScriptRoot\..\repair_offline_install.py")) {
    $target=Join-Path $Bundle (Split-Path $source -Leaf)
    Copy-Item -LiteralPath $source -Destination $target -Force
    $files[(Split-Path $target -Leaf)]=(Get-FileHash $target).Hash
}
$files | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Bundle 'SHA256.json') -Encoding ascii
Write-Output "Sealed offline bundle: $Bundle"
