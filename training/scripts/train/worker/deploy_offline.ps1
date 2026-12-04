param([string]$Destination='\\10.207.221.100\PhytoSim', [string]$Source)
$ErrorActionPreference='Stop'
if (!$Source) {$Source=Join-Path (Resolve-Path "$PSScriptRoot\..\..\..").Path 'runs\offline-cu121'}
$Source=(Resolve-Path -LiteralPath $Source).Path
$dst=Join-Path $Destination 'offline-cu121'
$index=Join-Path $Source 'SHA256.json'
if (!(Test-Path -LiteralPath $index)) {throw 'The verified offline bundle is not complete'}
& robocopy $Source $dst /E /Z /MT:2 /R:3 /W:5 /XJ /NFL /NDL /NP /XF *.part *.assembling *.bad-* /XD .ranges-*
if ($LASTEXITCODE -ge 8) {throw "SMB transfer failed, Robocopy $LASTEXITCODE. Run this command again from the session authenticated to DINO."}
if ((Get-FileHash $index).Hash -ne (Get-FileHash "$dst\SHA256.json").Hash) {throw 'Destination bundle inventory mismatch'}
$list=Get-Content -Raw -LiteralPath $index | ConvertFrom-Json
foreach ($entry in $list.PSObject.Properties) {
    $path=Join-Path $dst $entry.Name
    if ((Get-FileHash -LiteralPath $path).Hash -ne $entry.Value) {throw "Destination SHA-256 mismatch: $path"}
}
$marker=Join-Path $dst 'transfer-verified.json'
$temp="$marker.$PID.tmp"
@{ inventory_sha256=(Get-FileHash $index).Hash; verified_utc=[DateTime]::UtcNow.ToString('o') } | ConvertTo-Json | Set-Content -LiteralPath $temp -Encoding ascii
if (Test-Path $marker) {[IO.File]::Replace($temp,$marker,"$marker.previous")} else {[IO.File]::Move($temp,$marker)}
Write-Output "Verified offline bundle: $dst"
if ($Destination.StartsWith('\\')) {
    $collector=Join-Path $PSScriptRoot 'collect_cuda_receipt.ps1'
    $output=Join-Path (Resolve-Path "$PSScriptRoot\..\..\..").Path 'runs\received\DINO\cuda-installation.json'
    $lockHash=(Get-FileHash (Join-Path $Source 'wheelhouse\requirements.lock')).Hash
    Start-Process -WindowStyle Hidden -FilePath (Get-Process -Id $PID).Path -ArgumentList @('-NoProfile','-File',('"'+$collector+'"'),'-Share',('"'+$Destination+'"'),'-LockHash',$lockHash,'-Output',('"'+$output+'"'))
    Write-Output "Waiting for the DINO CUDA receipt in the background: $output"
}
