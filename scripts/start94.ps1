param(
    [string]$IsaacRoot,
    [string]$Scene,
    [string]$Evis,
    [string]$Batch,
    [string]$Config,
    [string]$Experiments,
    [ValidateSet("default","d3d12")][string]$Graphics = "d3d12",
    [switch]$SmokeTest
)

$ErrorActionPreference = "Stop"
$originalRoot = Split-Path -Parent $PSScriptRoot
$root = $originalRoot
$mapping = $null
$parameters = @{}
foreach ($key in $PSBoundParameters.Keys) { $parameters[$key] = $PSBoundParameters[$key] }
$parameters.Graphics = $Graphics
try {
    if ($originalRoot -match '[^\x00-\x7F]') {
        foreach ($letter in @("M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z")) {
            if (Get-PSDrive -Name $letter -ErrorAction SilentlyContinue) { continue }
            $candidate = $letter + ':'
            subst.exe $candidate $originalRoot
            if ($LASTEXITCODE -eq 0) {
                $mapping = $candidate
                break
            }
        }
        if (-not $mapping) { throw "Could not make an ASCII path for $originalRoot" }
        $root = $mapping + '\'
        foreach ($key in @("IsaacRoot","Scene","Evis","Batch","Config","Experiments")) {
            $value = $parameters[$key]
            if ($value -and [IO.Path]::IsPathFullyQualified($value)) {
                $value = [IO.Path]::GetFullPath($value)
                if ($value.StartsWith($originalRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
                    $parameters[$key] = Join-Path $root $value.Substring($originalRoot.Length + 1)
                }
            }
        }
    }
    if (-not $SmokeTest -and -not $Scene -and -not $Config) {
        $compactScene = Join-Path $root "assets/jezero_rtx/terrain_scene.usdc"
        if (Test-Path -LiteralPath $compactScene) { $parameters.Scene = $compactScene }
    }
    & (Join-Path $root "scripts/isaac94.ps1") @parameters
    $applicationExit = $LASTEXITCODE
} finally {
    if ($mapping) { subst.exe $mapping /D }
}
exit $applicationExit
