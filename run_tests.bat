@echo off
title AI Object Detection System - Automated Test Suite
cls
echo =====================================================================
echo    AI OBJECT DETECTION SYSTEM - VERIFIED AUTOMATED TEST SUITE
echo =====================================================================
echo.

if exist "weapon_env\Scripts\python.exe" (
    set "PYTHON_EXE=weapon_env\Scripts\python.exe"
) else if exist "C:\Users\VASANTHA J N\anaconda3\python.exe" (
    set "PYTHON_EXE=C:\Users\VASANTHA J N\anaconda3\python.exe"
) else (
    set "PYTHON_EXE=python"
)

"%PYTHON_EXE%" -m unittest discover -s tests -p "test_*.py" -v
echo.
echo =====================================================================
echo Test suite execution completed.
echo =====================================================================
pause

