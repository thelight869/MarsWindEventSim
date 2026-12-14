param([string]$Batch, [string]$Python = "python")
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if ($Batch) { & $Python -m src.preview_app --batch $Batch }
    else { & $Python -m src.preview_app }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
