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

echo [START] Using Python runtime: %PY_EXE%
if exist "models\cvddm\best.pt" (
    echo [OK] CVDDM checkpoint verified: models\cvddm\best.pt
) else (
    echo [WARN] CVDDM checkpoint missing at models\cvddm\best.pt
    echo [HINT] Run DOWNLOAD_MODELS.bat to fetch vision weights from GitHub Release v1.0.0.
)

if exist "models\akm\qwen2.5-1.5b-instruct-q4_k_m.gguf" (
    echo [OK] AKM SLM verified: models\akm\qwen2.5-1.5b-instruct-q4_k_m.gguf
) else (
    echo [INFO] Qwen2.5-1.5B GGUF not found; AKM will use Deterministic Knowledge Graph fallback.
    echo [HINT] Run DOWNLOAD_MODELS.bat to fetch Qwen2.5-1.5B-Instruct Q4_K_M.
)

"%PY_EXE%" manage.py start %*
exit /b %errorlevel%
