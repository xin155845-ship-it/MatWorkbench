param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Compiler,
    [Parameter(Mandatory=$true)][string]$BuildRoot,
    [Parameter(Mandatory=$true)][string]$ReleaseDir,
    [string]$ControlWheelDirectory = '',
    [string]$VerifiedControlWheel = '',
    [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $ControlWheelDirectory) { $ControlWheelDirectory = Join-Path $PSScriptRoot 'wheels' }
$BuildRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildRoot)
$ReleaseDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReleaseDir)
$ControlWheelDirectory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ControlWheelDirectory)
$verifiedPath = if ($VerifiedControlWheel) { (Resolve-Path -LiteralPath $VerifiedControlWheel).Path } else { '' }
Push-Location -LiteralPath $projectRoot
try {
    New-Item -ItemType Directory -Force -Path $BuildRoot, $ReleaseDir, $ControlWheelDirectory | Out-Null
    if (-not $SkipTests) {
        & $Python -m pytest
        if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed' }
    }
    & $Python -m ruff check src tests scripts
    if ($LASTEXITCODE -ne 0) { throw 'Static checks failed' }
    if ($VerifiedControlWheel) {
        # Preserve the exact bytes already exercised by real Linux calculations.
        # Rebuilding an equivalent wheel can change its ZIP timestamp and SHA.
        $verifiedHash = (Get-FileHash -LiteralPath $verifiedPath -Algorithm SHA256).Hash
        & $Python -c 'import sys; sys.path.insert(0,sys.argv[2]); from pathlib import Path; from scripts.verify_science import windows_identity, wheel_identity, verify_windows_wheel; verify_windows_wheel(windows_identity(), wheel_identity(Path(sys.argv[1])))' $verifiedPath (Join-Path $projectRoot 'src')
        if ($LASTEXITCODE -ne 0) { throw 'Verified control wheel does not match the current imported project sources' }
        $destinationWheel = Join-Path ([IO.Path]::GetFullPath($ControlWheelDirectory)) ([IO.Path]::GetFileName($verifiedPath))
        if (-not [string]::Equals($verifiedPath, $destinationWheel, [StringComparison]::OrdinalIgnoreCase)) {
            Copy-Item -LiteralPath $verifiedPath -Destination $destinationWheel -Force
        }
        if ((Get-FileHash -LiteralPath $destinationWheel -Algorithm SHA256).Hash -ne $verifiedHash) {
            throw 'Control wheel bytes changed during identity verification or copy'
        }
    } else {
        & $Python -m pip wheel --no-deps --wheel-dir $ControlWheelDirectory .
        if ($LASTEXITCODE -ne 0) { throw 'Wheel build failed' }
    }
    $controlWheels = @(Get-ChildItem -LiteralPath $ControlWheelDirectory -Filter 'matworkbench-*.whl' -File)
    if ($controlWheels.Count -ne 1) { throw 'Control wheel directory must contain exactly one MatWorkbench wheel; isolate this release to prevent installing a different candidate' }
    & $Python "$PSScriptRoot/collect_licenses.py"
    if ($LASTEXITCODE -ne 0) { throw 'License collection failed' }
    & $Python -m pip freeze --all | Where-Object {
        $_ -notmatch '^# Editable install' -and $_ -notmatch '^-e ' -and $_ -notmatch '^matworkbench(?:==|\s*@)'
    } | Set-Content -Encoding utf8 "$projectRoot/docs/windows-build-lock.txt"
    $originalBuildPath = $env:PATH
    $originalControlWheelDirectory = $env:MATWORK_CONTROL_WHEEL_DIR
    try {
        $interpreterBase = (& $Python -c 'import sys; print(sys.base_prefix)').Trim()
        $pythonScripts = Split-Path -Parent (Resolve-Path -LiteralPath $Python).Path
        $systemDirectory = Join-Path $env:SystemRoot 'System32'
        $env:PATH = (@($pythonScripts, $interpreterBase, $systemDirectory, $env:SystemRoot,
                       (Join-Path $systemDirectory 'Wbem'),
                       (Join-Path $systemDirectory 'WindowsPowerShell/v1.0')) | Select-Object -Unique) -join ';'
        $env:MATWORK_CONTROL_WHEEL_DIR = [IO.Path]::GetFullPath($ControlWheelDirectory)
        & $Python -m PyInstaller --noconfirm --clean --workpath "$BuildRoot/pyinstaller" --distpath "$BuildRoot/dist" "$PSScriptRoot/MatWorkbench.spec"
        if ($LASTEXITCODE -ne 0) { throw 'Desktop executable build failed' }
    } finally {
        $env:PATH = $originalBuildPath
        $env:MATWORK_CONTROL_WHEEL_DIR = $originalControlWheelDirectory
    }
    & $Compiler "/DBuildDir=$BuildRoot/dist/MatWorkbench" "/DOutputDir=$ReleaseDir" "$PSScriptRoot/installer.iss"
    if ($LASTEXITCODE -ne 0) { throw 'Installer build failed' }
} finally { Pop-Location }
