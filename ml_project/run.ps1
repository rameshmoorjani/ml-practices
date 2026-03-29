# ML Practices - PowerShell Quick Start Script
# Usage: .\run.ps1

Write-Host ""
Write-Host "========================================================================"
Write-Host "         ML PRACTICES - QUICK START SCRIPT (PowerShell)"
Write-Host "========================================================================"
Write-Host ""

# Check if Python is installed
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✓ Found Python: $pythonVersion"
} catch {
    Write-Host "ERROR: Python is not installed or not in PATH"
    Write-Host "Please install Python 3.8+ from https://www.python.org/"
    Read-Host "Press Enter to exit"
    exit 1
}

# Install dependencies
Write-Host "[1/3] Installing dependencies..."
pip install -q -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to install dependencies"
    Write-Host "Trying again with verbose output..."
    pip install -r requirements.txt
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Host "✓ Dependencies installed successfully"

# Create output directory
Write-Host ""
Write-Host "[2/3] Creating output directory..."
if (-not (Test-Path "output")) {
    New-Item -ItemType Directory -Path "output" -Force | Out-Null
}
Write-Host "✓ Output directory ready"

# Run the project
Write-Host ""
Write-Host "[3/3] Running ML Practices Project..."
Write-Host ""
Write-Host "========================================================================"
Write-Host ""

python main.py
$exitCode = $LASTEXITCODE

if ($exitCode -ne 0) {
    Write-Host ""
    Write-Host "ERROR: Project execution failed (Exit code: $exitCode)"
    Write-Host "Check output/execution.log for details"
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "========================================================================"
Write-Host "✓ PROJECT COMPLETED SUCCESSFULLY!"
Write-Host "========================================================================"
Write-Host ""
Write-Host "Results saved to 'output' directory:"
Write-Host "  - 01_polynomial_regression.png"
Write-Host "  - 02_regularization_tuning.png"
Write-Host "  - 03_model_comparison.png"
Write-Host "  - 04_nn_regularization_tuning.png"
Write-Host "  - *.json files with metrics"
Write-Host "  - execution.log"
Write-Host ""
Read-Host "Press Enter to exit"
