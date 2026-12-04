. "$PSScriptRoot\common.ps1"
Set-Location -LiteralPath $ProjectRoot
Confirm-Payload
$audit = Get-Content 'snapshot/validation.json' -Raw | ConvertFrom-Json
if ($audit.kind -ne 'final') {throw 'Full training requires a packaged final snapshot.'}
$work = Join-Path $ProjectRoot "runs\$env:COMPUTERNAME\vision"
if (!(Test-Path "$work\probe.json")) { & "$PSScriptRoot\benchmark_worker.ps1" }
Invoke-Checked $Py @('scripts/train/local_job.py','vision','--work',$work)
