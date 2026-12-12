@echo off
title House Price Prediction - Streamlit
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run these first:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b
)

echo Starting the dashboard... (it opens in your browser)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
