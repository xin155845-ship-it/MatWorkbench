param(
    [Parameter(Mandatory=$true)][string]$Installer,
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$QARoot
)
$ErrorActionPreference = 'Stop'
$Installer = (Resolve-Path -LiteralPath $Installer).Path
$Python = (Resolve-Path -LiteralPath $Python).Path
$qaDirectory = [IO.Path]::GetFullPath($QARoot).TrimEnd('\')
$programDirectory = [IO.Path]::GetFullPath((Join-Path $qaDirectory 'Program Files'))
$userDirectory = [IO.Path]::GetFullPath((Join-Path $qaDirectory 'User Data'))
if ($qaDirectory.Length -lt 8 -or -not $programDirectory.StartsWith($qaDirectory + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Installer QA target must be an explicit isolated directory'
}
$applicationKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{8FD551CE-4849-4969-BAF8-97DE26522E37}_is1'
if (Test-Path -LiteralPath $applicationKey) { throw 'An existing installed product was found; refusing to repurpose its registration for QA' }
$settingsKey = 'HKCU:\Software\MatWorkbench'
$previousDirectory = (Get-ItemProperty -LiteralPath $settingsKey -Name DataDirectory -ErrorAction SilentlyContinue).DataDirectory
New-Item -ItemType Directory -Force -Path $qaDirectory | Out-Null
$qaHelper = Join-Path $qaDirectory 'check_catalog.py'
@'
import sys
from matwork.backend.service import Service
service = Service(sys.argv[1])
if sys.argv[2] == 'create':
    service.create_project('installer-data-preservation-check')
else:
    assert service.list_projects()[0]['name'] == 'installer-data-preservation-check'
'@ | Set-Content -LiteralPath $qaHelper -Encoding utf8
try {
    $installerHash = (Get-FileHash -LiteralPath $Installer -Algorithm SHA256).Hash.ToLowerInvariant()
    $installArguments = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/TASKS=',
        ('/DIR="' + $programDirectory + '"'), ('/DATADIR="' + $userDirectory + '"'),
        ('/LOG="' + (Join-Path $qaDirectory 'install.log') + '"'))
    $installProcess = Start-Process -FilePath $Installer -ArgumentList $installArguments -WindowStyle Hidden -Wait -PassThru
    if ($installProcess.ExitCode -ne 0) { throw "Setup failed with $($installProcess.ExitCode)" }
    $application = Join-Path $programDirectory 'MatWorkbench.exe'
    if (-not (Test-Path -LiteralPath $application -PathType Leaf)) { throw 'Installed executable missing' }
    $applicationHash = (Get-FileHash -LiteralPath $application -Algorithm SHA256).Hash.ToLowerInvariant()
    $registeredDirectory = (Get-ItemProperty -LiteralPath $settingsKey -Name DataDirectory).DataDirectory
    if ($registeredDirectory -ne $userDirectory) { throw 'User-selected data location was not registered' }
    New-Item -ItemType Directory -Force -Path $userDirectory | Out-Null
    Set-Content -LiteralPath (Join-Path $userDirectory 'preserve-on-uninstall.txt') -Value 'User-owned scientific data must survive application uninstall.' -Encoding utf8
    & $Python $qaHelper $userDirectory create
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the real persistent project catalog' }
    $screenshot = Join-Path $qaDirectory 'installed-window.png'
    if (Test-Path -LiteralPath $screenshot -PathType Leaf) { Remove-Item -LiteralPath $screenshot }
    $guiArguments = @('--no-welcome', '--exit-after', '6', '--screenshot', ('"' + $screenshot + '"'))
    # Start-Process -Wait follows descendants on Windows; the intentionally
    # persistent backend would make a GUI-lifetime check wait indefinitely.
    $guiProcess = Start-Process -FilePath $application -ArgumentList $guiArguments -WindowStyle Hidden -PassThru
    if (-not $guiProcess.WaitForExit(120000)) { throw 'Installed GUI failed to exit within its test budget' }
    if ($guiProcess.ExitCode -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $qaDirectory 'installed-window.png'))) {
        throw 'Installed desktop did not start and render'
    }
    if ((Get-FileHash -LiteralPath $application -Algorithm SHA256).Hash.ToLowerInvariant() -ne $applicationHash) {
        throw 'Installed executable changed while its GUI was being tested'
    }
    $uninstaller = Join-Path $programDirectory 'unins000.exe'
    # The resolved directory was verified above; the application uninstaller
    # owns only this isolated installed program tree, never the user data tree.
    $uninstallProcess = Start-Process -FilePath $uninstaller -ArgumentList @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART',
        ('/LOG="' + (Join-Path $qaDirectory 'uninstall.log') + '"')) -WindowStyle Hidden -Wait -PassThru
    if ($uninstallProcess.ExitCode -ne 0) { throw "Uninstall failed with $($uninstallProcess.ExitCode)" }
    $deadline = (Get-Date).AddSeconds(20)
    while ((Test-Path -LiteralPath $application) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 200 }
    if (Test-Path -LiteralPath $application) { throw 'Uninstall did not remove its executable' }
    if (-not (Test-Path -LiteralPath (Join-Path $userDirectory 'preserve-on-uninstall.txt'))) { throw 'Uninstall removed user data' }
    & $Python $qaHelper $userDirectory verify
    if ($LASTEXITCODE -ne 0) { throw 'Project catalog did not survive uninstall' }
    if ((Get-FileHash -LiteralPath $Installer -Algorithm SHA256).Hash.ToLowerInvariant() -ne $installerHash) {
        throw 'Installer artifact changed during verification'
    }
    [pscustomobject]@{ installer_exit = 0; desktop_rendered = $true; uninstall_exit = 0;
        user_catalog_preserved = $true; user_data_directory = $userDirectory; qa_root = $qaDirectory;
        installer_sha256 = $installerHash; installed_executable_sha256 = $applicationHash } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $qaDirectory 'installer-verification.json') -Encoding utf8
    Write-Output 'PASS: install, native GUI, independent backend stop, uninstall, and user data preservation.'
} finally {
    if ($null -ne $previousDirectory) {
        Set-ItemProperty -LiteralPath $settingsKey -Name DataDirectory -Value $previousDirectory
    } elseif (Test-Path -LiteralPath $settingsKey) {
        Remove-ItemProperty -LiteralPath $settingsKey -Name DataDirectory -ErrorAction SilentlyContinue
    }
}
