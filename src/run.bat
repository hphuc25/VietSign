@echo off
cd /d "%~dp0backend"
where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [Loi] Chua cai uv. Chay lenh sau trong PowerShell:
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    pause
    exit /b 1
)
if not exist ".venv" (
    echo [Info] Tao venv Python 3.11...
    uv venv --python 3.11 .venv
    if %errorlevel% neq 0 (
        echo [Loi] Python 3.11 chua duoc cai. Chay: uv python install 3.11
        pause
        exit /b 1
    )
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
)
echo [Info] Khoi dong server tai http://localhost:8000
.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
pause