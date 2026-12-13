param(
    [switch]$Ml,
    [switch]$NoDoctor
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Host "Creating .venv with the system Python..."
    python -m venv .venv
}

& $Python -m pip install --upgrade pip
& $Python -m pip install -e .

if ($Ml) {
    Write-Host "Installing the CUDA 12.8 PyTorch build (large download)..."
    & $Python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    & $Python -m pip install -e ".[ml,dev]"
}

if (-not $NoDoctor) {
    & $Python -m tutee doctor
}

Write-Host ""
Write-Host "Next:"
Write-Host "  .\.venv\Scripts\python.exe -m tutee setup --yes"
Write-Host "  .\.venv\Scripts\python.exe -m tutee capture start"
if (-not $Ml) {
    Write-Host "  Install the training stack: .\bootstrap.ps1 -Ml"
}
