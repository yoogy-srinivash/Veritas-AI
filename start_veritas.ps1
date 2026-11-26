<#
.SYNOPSIS
Launch the Veritas AI FastAPI backend and React Vite frontend in a single command.
#>

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $Root "frontend"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment Python not found at $VenvPython"
}
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "Installing frontend dependencies..."
    Push-Location $FrontendDir
    npm install
    Pop-Location
}

Write-Host "Starting Veritas AI FastAPI backend on http://127.0.0.1:8000 ..."
$backend = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "src.api.app:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root `
    -PassThru

try {
    Write-Host "Starting Veritas AI React frontend on http://127.0.0.1:5173 ..."
    Push-Location $FrontendDir
    npm run dev
}
finally {
    Pop-Location -ErrorAction SilentlyContinue
    if ($backend -and -not $backend.HasExited) {
        Write-Host "Stopping backend process (PID $($backend.Id))..."
        Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
    }
}
