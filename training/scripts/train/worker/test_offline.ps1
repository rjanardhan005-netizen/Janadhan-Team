param([string]$Bundle,[string]$TestRoot)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot\..\..\..").Path
if (!$Bundle) {$Bundle=Join-Path $root 'runs\offline-cu121'}
if (!$TestRoot) {$TestRoot=Join-Path $root 'runs\worker-install-test'}
$wheelhouse=Join-Path $Bundle 'wheelhouse'
$lock=Join-Path $wheelhouse 'requirements.lock'
if (!(Test-Path (Join-Path $wheelhouse 'SHA256.json'))) {throw 'Wheelhouse is incomplete'}
$py=Join-Path $TestRoot '.venv\Scripts\python.exe'
if (!(Test-Path $py)) {
    & (Join-Path $root '.venv\Scripts\python.exe') -m venv (Join-Path $TestRoot '.venv')
    if ($LASTEXITCODE) {throw 'Failed to create test venv'}
}
& $py -m pip --isolated --disable-pip-version-check install --no-index --only-binary=:all: --require-hashes --find-links $wheelhouse -r $lock
if ($LASTEXITCODE) {throw 'Offline resolution or installation failed'}
& $py "$PSScriptRoot\..\repair_offline_install.py" $wheelhouse
if ($LASTEXITCODE) {throw 'Offline distribution repair failed'}
& $py -m pip check
if ($LASTEXITCODE) {throw 'Dependency check failed'}
& $py "$PSScriptRoot\..\check_cuda.py" --receipt (Join-Path $TestRoot 'controller-cuda.json') --lock $lock
if ($LASTEXITCODE) {throw 'Native CUDA verification failed'}
& "$PSScriptRoot\seal_offline.ps1" -Bundle $Bundle
