@echo off
title House Sales API (FastAPI)
cd /d "%~dp0"
".venv\Scripts\python.exe" -m uvicorn api_server:app --port 8000
pause
