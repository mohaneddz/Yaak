<#
.SYNOPSIS
  Launch Veil locally (Web mode or Tauri 2 Desktop mode).
#>
param(
  [ValidateSet("web", "desktop")]
  [string]$Mode = "web"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root "backend\.venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
  throw "Backend venv not found. Run .\scripts\install.ps1 first."
}

if ($Mode -eq "desktop") {
  $Exe = Join-Path $Root "src-tauri\target\release\yaak.exe"
  if (-not (Test-Path $Exe)) {
    Write-Host "Building Yaak Tauri desktop executable first..." -ForegroundColor Cyan
    Push-Location (Join-Path $Root "frontend")
    pnpm build
    Pop-Location
    Push-Location (Join-Path $Root "src-tauri")
    cargo build --release
    Pop-Location
  }
  $env:VEIL_ROOT = $Root
  Write-Host "Launching Yaak Desktop ($Exe)..." -ForegroundColor Magenta
  Start-Process -FilePath $Exe -WorkingDirectory $Root
  exit 0
}

Write-Host "Starting Yaak Local Backend (127.0.0.1:8765)..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath $VenvPy `
  -ArgumentList @("-m", "uvicorn", "veil.main:app", "--app-dir", (Join-Path $Root "backend"), "--host", "127.0.0.1", "--port", "8765") `
  -WorkingDirectory $Root -PassThru

try {
  Start-Sleep -Seconds 2
  Write-Host "Starting Yaak Frontend (http://127.0.0.1:5173)..." -ForegroundColor Magenta
  Start-Process "http://127.0.0.1:5173"
  Push-Location (Join-Path $Root "frontend")
  pnpm dev
  Pop-Location
} finally {
  if ($backendProc -and -not $backendProc.HasExited) {
    Write-Host "Stopping local backend..." -ForegroundColor Yellow
    Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
  }
}
