<#
.SYNOPSIS
  Install Veil local dependencies (isolated Python 3.11 venv + React/Vite frontend).
#>
param(
  [switch]$WithAsr,
  [switch]$BuildDesktop
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== Veil v0.4.0 Installer ===" -ForegroundColor Magenta

# 1. Check required system binaries
foreach ($bin in @("ffmpeg", "ffprobe", "node", "npm")) {
  if (-not (Get-Command $bin -ErrorAction SilentlyContinue)) {
    throw "Required tool '$bin' was not found in PATH. Please install it first."
  }
}

# 2. Setup isolated Python 3.11 environment
$VenvPy = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
  if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "Creating isolated Python 3.11 venv with uv..." -ForegroundColor Cyan
    uv venv --python 3.11 backend\.venv
  } else {
    Write-Host "Creating Python venv with system python..." -ForegroundColor Cyan
    python -m venv backend\.venv
  }
}

# 3. Install backend Python packages
$CorePkgs = @(
  "fastapi", "uvicorn[standard]", "pydantic", "python-multipart",
  "opencv-python-headless", "numpy", "pillow", "pysubs2",
  "scenedetect", "nudenet", "pytest", "httpx"
)
if ($WithAsr) {
  $CorePkgs += "faster-whisper"
}

if (Get-Command uv -ErrorAction SilentlyContinue) {
  uv pip install --python $VenvPy @CorePkgs
} else {
  & $VenvPy -m pip install --upgrade pip
  & $VenvPy -m pip install @CorePkgs
}

# 4. Install & build frontend
Write-Host "Installing and building React/Vite frontend..." -ForegroundColor Cyan
Push-Location (Join-Path $Root "frontend")
npm install --no-audit --no-fund
npm run build
Pop-Location

# 5. Optional Tauri 2 desktop binary build
if ($BuildDesktop) {
  if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust/Cargo is required for -BuildDesktop."
  }
  Write-Host "Building Tauri 2 desktop executable..." -ForegroundColor Cyan
  Push-Location (Join-Path $Root "src-tauri")
  cargo build --release
  Pop-Location
}

# 6. Verify dependencies
Write-Host "Running local dependency diagnostics..." -ForegroundColor Cyan
& $VenvPy (Join-Path $Root "scripts\check_deps.py")

Write-Host "Veil installation complete! Run .\scripts\launch.ps1 to start." -ForegroundColor Green
