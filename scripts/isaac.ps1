param(
    [string]$IsaacRoot,
    [string]$Scene,
    [string]$Evis,
    [string]$Batch,
    [string]$Config,
    [string]$Experiments,
    [ValidateSet("default","d3d12")][string]$Graphics = "default",
    [switch]$SmokeTest
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $IsaacRoot) { $IsaacRoot = Join-Path $root "third_party/isaacsim" }
if (-not $Evis) {
    foreach ($candidate in @("EVIS-isaac", "EVIS", "isaac-sim-event-camera-plugin-main", "EVIS-core")) {
        $Evis = Join-Path $root "third_party/$candidate"
        if (Test-Path -LiteralPath (Join-Path $Evis "dvs_gen/dvs/processor.py")) { break }
    }
}
$python = Join-Path $IsaacRoot "python.bat"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Missing Isaac Sim Python: $python" }
$cli = @("-m", "src.isaac_app", "--evis", $Evis, "--graphics", $Graphics)
if ($SmokeTest) { $cli += "--smoke-test" }
else {
    if (-not $Scene -and -not $Config) { $Scene = Join-Path $root "assets/jezero_plain.usdz" }
    if ($Scene) { $cli += @("--scene", $Scene) }
}
if ($Batch) { $cli += @("--batch", $Batch) }
if ($Config) { $cli += @("--config", $Config) }
if ($Experiments) { $cli += @("--experiments", $Experiments) }
$previousPythonPath = $env:PYTHONPATH
$localPackages = Join-Path $root "third_party/isaac-deps"
if (Test-Path -LiteralPath $localPackages -PathType Container) {
    $env:PYTHONPATH = (@($localPackages, $previousPythonPath) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
}
Push-Location -LiteralPath $root
try {
    & $python @cli
    exit $LASTEXITCODE
} finally {
    Pop-Location
    $env:PYTHONPATH = $previousPythonPath
}
