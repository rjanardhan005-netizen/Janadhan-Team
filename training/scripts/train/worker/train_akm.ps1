param([Parameter(Mandatory)][ValidateSet('pretrain','sft')] [string]$Stage,
      [Parameter(Mandatory)][string]$SnapshotId, [switch]$Train)
. "$PSScriptRoot\common.ps1"
if ($SnapshotId -notmatch '^[A-Za-z0-9_-]+$') {throw 'Invalid snapshot identifier'}
Set-Location -LiteralPath $ProjectRoot
$work = Join-Path $ProjectRoot "runs\$env:COMPUTERNAME\akm-$SnapshotId"
$flags = @('scripts/train/local_job.py',$Stage,'--work',$work)
if ($Train) { $flags += '--train' }
Invoke-Checked $Py $flags
