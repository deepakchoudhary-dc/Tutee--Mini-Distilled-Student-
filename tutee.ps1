# Run Tutee with all state and model caches inside this folder.
# Usage: .\tutee.ps1 doctor

$root = $PSScriptRoot
if (-not $env:TUTEE_HOME) {
    $env:TUTEE_HOME = Join-Path $root ".tutee"
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
if (-not $env:HF_HOME) {
    $env:HF_HOME = Join-Path $root ".cache\huggingface"
    $env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
}
if (-not $env:TORCH_HOME) {
    $env:TORCH_HOME = Join-Path $root ".cache\torch"
}

& (Join-Path $root ".venv\Scripts\tutee.exe") @args
exit $LASTEXITCODE
