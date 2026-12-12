@echo off
title Train and tune (PyTorch + MLflow)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run these first:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b
)

".venv\Scripts\python.exe" train.py
pause
