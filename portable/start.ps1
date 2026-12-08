param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$exe = Join-Path $root 'desktop/MatWorkbench.exe'
$image = Join-Path $root 'runtime.tar.gz'
$shaFile = Join-Path $root 'runtime.sha256'
$data = Join-Path $root 'user-data'
$disk = Join-Path $root 'linux-disk'
$tag = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToUpperInvariant()))).Replace('-','').Substring(0,12)
$distro = "MatWorkbench-Public-$tag"
if (!(Test-Path -LiteralPath $exe) -or !(Test-Path -LiteralPath $image) -or !(Test-Path -LiteralPath $shaFile)) { throw 'Extract the complete Windows release package first.' }
if (!(Get-Command wsl.exe -ErrorAction SilentlyContinue)) { throw 'Windows 10/11 x64 with WSL 2 support is required. Enable WSL in Windows Features.' }
wsl.exe --status | Out-Null
if ($LASTEXITCODE -ne 0) {
    $setup = Start-Process wsl.exe -ArgumentList '--install','--no-distribution' -Verb RunAs -Wait -PassThru
    if ($setup.ExitCode -ne 0 -and $setup.ExitCode -ne 3010) { throw 'Windows could not enable WSL. Check virtualization and Windows Update.' }
    throw 'Windows enabled WSL. Restart if requested, then double-click start.cmd again.'
}
$names = @(wsl.exe --list --quiet | ForEach-Object { ($_ -replace "`0",'').Trim() })
if ($distro -notin $names) {
    if ((Get-FileHash -LiteralPath $image).Hash -ne (Get-Content -LiteralPath $shaFile -Raw).Trim()) { throw 'Runtime checksum mismatch. Re-extract the package.' }
    New-Item -ItemType Directory -Force $disk | Out-Null
    wsl.exe --import $distro $disk $image --version 2
    if ($LASTEXITCODE -ne 0) { throw 'Runtime import failed. Check free disk space and WSL status.' }
}
wsl.exe -d $distro -u matwork -- /opt/matwork/venv/bin/python -m matwork.aiida_worker --profile matwork initialize
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the private AiiDA profile.' }
New-Item -ItemType Directory -Force $data | Out-Null
$env:MATWORK_DATA_DIR = $data
$config = Join-Path $data 'portable-runtime.json'
@{distribution=$distro;profile='matwork';linux_python='/opt/matwork/venv/bin/python';linux_user='matwork'} | ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath $config
$reply = Join-Path $data 'portable-response.json'
function Invoke-LocalApi($method,$route,$body) {
    $argsList = @('--api',$method,$route,'--api-output',('"' + $reply + '"'))
    if ($body) { $argsList += @('--api-body',('"' + $body + '"')) }
    # The API command may start a persistent backend. Only await the CLI process.
    $p = Start-Process $exe -ArgumentList $argsList -PassThru -WindowStyle Hidden
    if (!$p.WaitForExit(180000)) { throw "MatWorkbench API timed out. See $reply" }
    if ($p.ExitCode -ne 0) { throw "MatWorkbench API failed. See $reply" }
    Get-Content -LiteralPath $reply -Raw -Encoding UTF8 | ConvertFrom-Json
}
$null = Invoke-LocalApi PATCH /settings $config
$health = Invoke-LocalApi GET /system/health
if (!$health.ok -or !$health.result.ready) { throw "Engine health verification failed. See $reply" }
if (!$CheckOnly) { Start-Process $exe -WorkingDirectory $root }
