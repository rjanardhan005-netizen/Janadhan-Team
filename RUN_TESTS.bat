@echo off
setlocal
cd /d "%~dp0"

if exist ".venv_gpu\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv_gpu\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    echo [ERROR] Neither .venv_gpu nor .venv found. Run SETUP.bat first.
    exit /b 1
)

echo [TEST] Using Python runtime: %PY_EXE%
if exist "models\cvddm\best.pt" (
    echo [OK] CVDDM checkpoint present: models\cvddm\best.pt
) else (
    echo [WARN] CVDDM checkpoint missing at models\cvddm\best.pt
)

"%PY_EXE%" -m pytest tests -q %*
exit /b %errorlevel%
