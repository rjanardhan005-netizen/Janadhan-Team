$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Py = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe exited with code $LASTEXITCODE" }
}
function Confirm-Payload {
    $index = Get-Content -LiteralPath (Join-Path $ProjectRoot 'SHA256.json') -Raw | ConvertFrom-Json
    foreach ($entry in $index.PSObject.Properties) {
        $path = [IO.Path]::GetFullPath((Join-Path $ProjectRoot $entry.Name))
        if (!$path.StartsWith($ProjectRoot + '\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Invalid inventory path'}
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -ne $entry.Value) {throw "SHA-256 mismatch in $path"}
    }
}
