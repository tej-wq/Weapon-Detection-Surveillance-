@echo off
title AI Object Detection System - Presentation Server
cls
echo =====================================================================
echo    AI-POWERED OBJECT DETECTION SYSTEM
echo    Deep Learning, CNN, Computer Vision, YOLOv8, YOLO11, FastAPI
echo =====================================================================
echo.

if exist "weapon_env\Scripts\python.exe" (
    set "PYTHON_EXE=weapon_env\Scripts\python.exe"
) else if exist "C:\Users\VASANTHA J N\anaconda3\python.exe" (
    set "PYTHON_EXE=C:\Users\VASANTHA J N\anaconda3\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo [1/3] Using Python: %PYTHON_EXE%
echo [2/3] Initializing SQLite database and model weights...
echo [3/3] Starting Uvicorn ASGI Server on port 8000...
echo.
echo Application URL:   http://localhost:8000
echo Swagger UI Docs:   http://localhost:8000/docs
echo Health Check:      http://localhost:8000/health
echo System Health:     http://localhost:8000/system/health
echo.
echo Press CTRL+C at any time to gracefully terminate the server.
echo =====================================================================
echo.
"%PYTHON_EXE%" -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
pause

