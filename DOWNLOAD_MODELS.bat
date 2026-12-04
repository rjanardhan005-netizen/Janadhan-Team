@echo off
setlocal
cd /d "%~dp0"

if exist ".venv_gpu\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv_gpu\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python 3.11+ not found on PATH.
        exit /b 1
    )
    set "PY_EXE=python"
)

echo [MODELS] Checking and downloading missing PhytoSim-AI models...
"%PY_EXE%" scripts\download_models.py %*
exit /b %errorlevel%
