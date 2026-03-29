@echo off
REM Quick Start Guide for ML Practices Project

setlocal enabledelayedexpansion
cd /d "%~dp0"

echo.
echo ====================================================================
echo         ML PRACTICES - QUICK START SCRIPT
echo ====================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo [1/3] Installing dependencies...
pip install -q -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    echo Trying without -q flag for more details...
    pip install -r requirements.txt
    pause
    exit /b 1
)
echo ✓ Dependencies installed successfully

echo.
echo [2/3] Creating output directory...
if not exist output mkdir output
echo ✓ Output directory ready

echo.
echo [3/3] Running ML Practices Project...
echo.
echo ====================================================================
echo.

python main.py
if errorlevel 1 (
    echo.
    echo ERROR: Project execution failed
    echo Check output/execution.log for details
    pause
    exit /b 1
)

echo.
echo ====================================================================
echo ✓ PROJECT COMPLETED SUCCESSFULLY!
echo ====================================================================
echo.
echo Results saved to 'output' directory:
echo   - 01_polynomial_regression.png
echo   - 02_regularization_tuning.png
echo   - 03_model_comparison.png
echo   - 04_nn_regularization_tuning.png
echo   - *.json files with metrics
echo   - execution.log
echo.
pause
endlocal
