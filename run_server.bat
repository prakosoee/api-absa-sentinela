@echo off
echo ============================================
echo Starting ABSA Sentinela API Server
echo ============================================
echo.

REM Activate virtual environment and start server
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause
