@echo off
setlocal
cd /d "%~dp0"

if exist "%~dp0.venv_gpu\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv_gpu\Scripts\python.exe"
) else (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
)

if not exist "%PY_EXE%" (
    echo [ERROR] No Python virtual environment found. Run SETUP.bat first.
    exit /b 1
)

echo Using self-contained Python runtime: %PY_EXE%
"%PY_EXE%" manage.py start %*
