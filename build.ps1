# Build script for SAS Audio Processor (Windows PowerShell)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "Building for Windows x86_64..."

# Create virtual environment if it doesn't exist
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
}

$Python = Join-Path $ScriptDir "venv\Scripts\python.exe"
$Pip = Join-Path $ScriptDir "venv\Scripts\pip.exe"
$PyInstaller = Join-Path $ScriptDir "venv\Scripts\pyinstaller.exe"

# Install dependencies
Write-Host "Installing dependencies..."
& $Python -m pip install --upgrade pip "setuptools>=61.0,<81"
& $Pip install -r requirements.txt
& $Pip install -e .

# Run PyInstaller
Write-Host "Building binary..."
& $PyInstaller sas-processor.spec --clean --noconfirm

$OutputDir = "dist\sas-processor"
$ExePath = Join-Path $OutputDir "sas-processor.exe"
if (-not (Test-Path $ExePath)) {
    Write-Error "Error: Build output not found at $ExePath"
    exit 1
}

$NewName = "dist\sas-processor-windows-x86_64"
if (Test-Path $NewName) {
    Remove-Item -Recurse -Force $NewName
}
Move-Item $OutputDir $NewName
Write-Host "Build complete: $NewName"

$SmokeExe = Join-Path $NewName "sas-processor.exe"
Write-Host ""
Write-Host "Testing binary..."
& $SmokeExe --help
& $SmokeExe ping

Write-Host ""
Write-Host "Build successful!"
