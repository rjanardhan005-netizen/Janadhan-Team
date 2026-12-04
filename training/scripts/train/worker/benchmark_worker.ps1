. "$PSScriptRoot\common.ps1"
Confirm-Payload
Set-Location -LiteralPath $ProjectRoot
$Work = Join-Path $ProjectRoot "runs\$env:COMPUTERNAME\vision"
New-Item -ItemType Directory -Force -Path $Work | Out-Null
[ordered]@{
    machine=$env:COMPUTERNAME
    cpu=(Get-CimInstance Win32_Processor).Name
    ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    free_bytes=(Get-Item -LiteralPath $ProjectRoot).PSDrive.Free
    gpu=(& nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader)
} | ConvertTo-Json | Set-Content -LiteralPath "$Work\hardware.json"
Invoke-Checked $Py @('scripts/train/probe.py','vision','--manifest','snapshot/vision.jsonl','--taxonomy','snapshot/vision.taxonomy.json','--output',"$Work\probe.json")
