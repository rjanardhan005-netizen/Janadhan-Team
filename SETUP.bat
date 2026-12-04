@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11+ is required and was not found on PATH.
    exit /b 1
)
where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js 20+ is required and was not found on PATH.
    exit /b 1
)

set "MODE=auto"
if /i "%~1"=="--gpu" set "MODE=gpu"
if /i "%~1"=="--cpu" set "MODE=cpu"

if "%MODE%"=="auto" (
    where nvidia-smi >nul 2>&1
    if not errorlevel 1 (
        set "MODE=gpu"
    ) else (
        set "MODE=cpu"
    )
)

if "%MODE%"=="gpu" (
    echo [SETUP] Configuring GPU environment (.venv_gpu) with PyTorch CUDA...
    if not exist ".venv_gpu\Scripts\python.exe" python -m venv .venv_gpu
    if errorlevel 1 exit /b 1
    ".venv_gpu\Scripts\python.exe" -m pip install --upgrade pip
    if errorlevel 1 exit /b 1
    ".venv_gpu\Scripts\python.exe" -m pip install -r requirements.lock
    if errorlevel 1 exit /b 1
    ".venv_gpu\Scripts\python.exe" -m pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
    if errorlevel 1 exit /b 1
    set "PY_EXE=%~dp0.venv_gpu\Scripts\python.exe"
) else (
    echo [SETUP] Configuring CPU-only environment (.venv)...
    if not exist ".venv\Scripts\python.exe" python -m venv .venv
    if errorlevel 1 exit /b 1
    ".venv\Scripts\python.exe" -m pip install -r requirements.lock
    if errorlevel 1 exit /b 1
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
)

if not exist "node_modules" (
    call npm ci
    if errorlevel 1 exit /b 1
)
call npm run build
if errorlevel 1 exit /b 1

"%PY_EXE%" -m alembic upgrade head
if errorlevel 1 exit /b 1

echo [SETUP] Preparing Agricultural Knowledge Graph (knowledge/ag_kg.sqlite)...
"%PY_EXE%" -c "from backend.ag_kg import build_knowledge_graph; print(build_knowledge_graph(force=False))"
if errorlevel 1 exit /b 1

echo [SETUP] Verifying/downloading required models...
"%PY_EXE%" scripts\download_models.py
if errorlevel 1 (
    echo [WARN] Model download reported an issue. You can retry later with DOWNLOAD_MODELS.bat.
)

if exist "models\cvddm\best.pt" (
    echo [OK] Verified CVDDM checkpoint: models\cvddm\best.pt
) else (
    echo [WARN] CVDDM checkpoint missing: models\cvddm\best.pt
)
echo [SETUP] Complete using %PY_EXE%
