@echo off
cd /d "%~dp0"
for /f "usebackq tokens=1,* delims==" %%a in ("..\kenyas_trivia_backend\kenyastrivia\.env") do if "%%a"=="MODEL_SERVER_TOKEN" set "SERVICE_TOKEN=%%b"
set "CKPT=model\best_cards_fp16.pt"
set "POOL_SIZE=24"
".venv\Scripts\python.exe" -m uvicorn service.app:app --host 127.0.0.1 --port 8001
