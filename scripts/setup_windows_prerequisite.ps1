#requires -Version 5.1
<#
Install Microsoft's signed WSL MSI and VirtualMachinePlatform, never reboot.
Official sources: https://github.com/microsoft/WSL/releases/latest
https://learn.microsoft.com/windows/wsl/install#offline-install
Only the ApplyPrerequisite phase runs elevated. Distribution installation stays
in the original Windows user's context because WSL registrations are per user.
#>
[CmdletBinding()]
param(
    [switch]$ApplyPrerequisite,
    [string]$MsiPath = '',
    [string]$ExpectedSha = '',
    [string]$CacheDirectory = '',
    [string]$LogDirectory = ''
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
# A desktop app may inherit PSModulePath from a different PowerShell runtime.
# Load the Windows host's own modules explicitly rather than a PS7/cached copy.
foreach ($moduleName in @('Microsoft.PowerShell.Utility','Microsoft.PowerShell.Management','Microsoft.PowerShell.Security')) {
    $moduleManifest = Join-Path $PSHOME ('Modules/' + $moduleName + '/' + $moduleName + '.psd1')
    if (Test-Path -LiteralPath $moduleManifest) { Import-Module -Name $moduleManifest -ErrorAction Stop }
}
$script:PrerequisiteLog = $null

function Write-MatworkPrerequisiteLog([string]$Text) {
    $line = '[' + (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK') + '] ' + $Text
    Write-Host $line
    if ($script:PrerequisiteLog) { Add-Content -LiteralPath $script:PrerequisiteLog -Value $line -Encoding UTF8 }
}

function ConvertTo-MatworkPrerequisiteArgument([string]$Value) {
    if ($Value -and $Value -notmatch '[\s"]') { return $Value }
    $escaped = [regex]::Replace($Value, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return '"' + $escaped + '"'
}

function Test-MatworkAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-MatworkOfficialWslAsset {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $release = Invoke-RestMethod -Uri 'https://api.github.com/repos/microsoft/WSL/releases/latest' -Headers @{'User-Agent'='MatWorkbench-Runtime-Setup';'Accept'='application/vnd.github+json'} -TimeoutSec 60
    if ($release.draft -or $release.prerelease) { throw 'Official latest release was not a stable publication.' }
    $assets = @($release.assets | Where-Object { $_.name -match '^wsl\.[0-9]+(?:\.[0-9]+){2,3}\.x64\.msi$' })
    if ($assets.Count -ne 1) { throw 'Official release does not contain exactly one x64 WSL MSI.' }
    $asset = $assets[0]
    $uri = [uri]$asset.browser_download_url
    if ($uri.Scheme -ne 'https' -or $uri.Host -ne 'github.com' -or $uri.UserInfo -or $uri.Query -or $uri.Fragment -or
        $uri.AbsolutePath -notmatch '^/microsoft/WSL/releases/download/[^/]+/wsl\.[0-9.]+\.x64\.msi$' -or [IO.Path]::GetFileName($uri.LocalPath) -ne $asset.name) {
        throw 'The WSL asset URL is not the official Microsoft repository release path.'
    }
    if ($asset.size -le 0 -or $asset.size -gt 1GB) { throw 'Official asset size is outside the accepted MSI limit.' }
    $sha = ''
    if ($asset.PSObject.Properties.Name -contains 'digest' -and $asset.digest) {
        if ($asset.digest -notmatch '^sha256:([a-fA-F0-9]{64})$') { throw 'Official release digest is malformed or uses an unsupported algorithm.' }
        $sha = $Matches[1].ToLowerInvariant()
    }
    return @{name=$asset.name;url=$uri.AbsoluteUri;size=[long]$asset.size;sha256=$sha;release=$release.tag_name}
}

function Assert-MatworkMicrosoftMsi([string]$Path, [string]$Sha) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf) -or [IO.Path]::GetExtension($Path) -ne '.msi') { throw 'A local MSI file is required.' }
    if ((Get-Item -LiteralPath $Path).Length -gt 1GB) { throw 'MSI exceeds the 1GiB safety limit.' }
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Sha -and ($Sha -notmatch '^[a-fA-F0-9]{64}$' -or $actual -ne $Sha.ToLowerInvariant())) { throw 'WSL MSI SHA-256 verification failed.' }
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    if ($signature.Status -ne 'Valid' -or $null -eq $signature.SignerCertificate) { throw 'WSL MSI does not have a valid trusted Authenticode signature.' }
    $subject = $signature.SignerCertificate.Subject
    if ($subject -notmatch '(?:^|,\s*)O=Microsoft Corporation(?:,|$)' -or
        $signature.SignerCertificate.GetNameInfo([Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false) -ne 'Microsoft Corporation') {
        throw 'WSL MSI signer is not Microsoft Corporation.'
    }
    Write-MatworkPrerequisiteLog ('Verified Microsoft Authenticode signature and SHA-256: ' + $actual)
    return $actual
}

function ConvertFrom-MatworkPrerequisiteBytes([byte[]]$Bytes) {
    $sample = [Math]::Min(200, $Bytes.Length)
    $encoding = if (($Bytes.Length -ge 2 -and $Bytes[0] -eq 255 -and $Bytes[1] -eq 254) -or
        ($sample -gt 0 -and [Array]::IndexOf($Bytes, [byte]0, 0, $sample) -ge 0)) { [Text.Encoding]::Unicode } else { [Text.Encoding]::UTF8 }
    return $encoding.GetString($Bytes).TrimStart([char]0xfeff)
}

function Invoke-MatworkPrerequisiteNative([string]$Executable, [string[]]$Arguments) {
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $Executable
    $info.Arguments = (($Arguments | ForEach-Object { ConvertTo-MatworkPrerequisiteArgument $_ }) -join ' ')
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $process = New-Object Diagnostics.Process
    $process.StartInfo = $info
    $stdoutBytes = New-Object IO.MemoryStream
    $stderrBytes = New-Object IO.MemoryStream
    try {
        [void]$process.Start()
        $stdout = $process.StandardOutput.BaseStream.CopyToAsync($stdoutBytes)
        $stderr = $process.StandardError.BaseStream.CopyToAsync($stderrBytes)
        # Do not terminate servicing or msiexec mid-transaction. They finish with
        # native exit codes and /NoRestart, even if a calling UI is closed.
        $process.WaitForExit()
        [void]$stdout.GetAwaiter().GetResult()
        [void]$stderr.GetAwaiter().GetResult()
        $output = ((ConvertFrom-MatworkPrerequisiteBytes ($stdoutBytes.ToArray())) + "`n" +
                   (ConvertFrom-MatworkPrerequisiteBytes ($stderrBytes.ToArray()))).Trim()
        if ($output) { Write-MatworkPrerequisiteLog $output }
        return $process.ExitCode
    } finally {
        $stdoutBytes.Dispose()
        $stderrBytes.Dispose()
        $process.Dispose()
    }
}

function New-MatworkProtectedPrerequisiteDirectory {
    $base = Join-Path $env:ProgramData 'MatWorkbench/prerequisites'
    New-Item -ItemType Directory -Path $base -Force | Out-Null
    $target = Join-Path $base ([guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $target | Out-Null
    $acl = New-Object Security.AccessControl.DirectorySecurity
    $acl.SetAccessRuleProtection($true, $false)
    foreach ($sid in @('S-1-5-18','S-1-5-32-544')) {
        $identity = New-Object Security.Principal.SecurityIdentifier($sid)
        $rule = New-Object Security.AccessControl.FileSystemAccessRule($identity, 'FullControl', 'ContainerInherit,ObjectInherit', 'None', 'Allow')
        [void]$acl.AddAccessRule($rule)
    }
    Set-Acl -LiteralPath $target -AclObject $acl
    return $target
}

function Invoke-MatworkWindowsPrerequisiteSetup {
    [CmdletBinding()]
    param([switch]$ApplyPrerequisite, [string]$MsiPath='', [string]$ExpectedSha='', [string]$CacheDirectory='', [string]$LogDirectory='')
    if ($ApplyPrerequisite) {
        if (-not (Test-MatworkAdministrator)) { throw 'ApplyPrerequisite requires an elevated administrator process.' }
        if ($ExpectedSha -notmatch '^[a-fA-F0-9]{64}$') { throw 'An exact pinned SHA-256 is required for elevation.' }
        # Copy into an administrators/SYSTEM-only directory, then revalidate the
        # actual elevated installer bytes; user-writable source races cannot
        # change the package passed to msiexec.
        [void](Assert-MatworkMicrosoftMsi $MsiPath $ExpectedSha)
        $protected = New-MatworkProtectedPrerequisiteDirectory
        $protectedMsi = Join-Path $protected 'Microsoft-WSL-x64.msi'
        Copy-Item -LiteralPath $MsiPath -Destination $protectedMsi
        [void](Assert-MatworkMicrosoftMsi $protectedMsi $ExpectedSha)
        $script:PrerequisiteLog = Join-Path $protected 'prerequisite.log'
        Write-MatworkPrerequisiteLog 'Applying Windows prerequisite only. No distribution/default-user changes and no automatic restart.'
        $dism = Invoke-MatworkPrerequisiteNative (Join-Path $env:SystemRoot 'System32/dism.exe') @('/Online','/Enable-Feature','/FeatureName:VirtualMachinePlatform','/All','/NoRestart')
        if ($dism -notin @(0,3010)) { throw ('VirtualMachinePlatform servicing failed with exit ' + $dism) }
        $msiLog = Join-Path $protected 'wsl-msi.log'
        $installed = Invoke-MatworkPrerequisiteNative (Join-Path $env:SystemRoot 'System32/msiexec.exe') @('/i',$protectedMsi,'/qn','/norestart','REBOOT=ReallySuppress','/l*v',$msiLog)
        if ($installed -notin @(0,3010)) { throw ('Microsoft WSL MSI installation failed with exit ' + $installed) }
        Write-MatworkPrerequisiteLog ('Windows servicing completed. DISM=' + $dism + '; MSI=' + $installed + '. Review Windows restart requirements; the runtime still needs its own checks.')
        if ($dism -eq 3010 -or $installed -eq 3010) { return 3010 }
        return 0
    }
    $architecture = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    if ($architecture -ne 'AMD64') { throw 'This Windows prerequisite package supports x64 Windows only.' }
    if (-not $CacheDirectory) { $CacheDirectory = Join-Path $env:LOCALAPPDATA 'MatWorkbench/downloads' }
    if (-not $LogDirectory) { $LogDirectory = Join-Path $env:LOCALAPPDATA 'MatWorkbench/logs' }
    New-Item -ItemType Directory -Path $CacheDirectory -Force | Out-Null
    New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
    $script:PrerequisiteLog = Join-Path $LogDirectory ('windows-prerequisite-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + $PID + '.log')
    $asset = Get-MatworkOfficialWslAsset
    Write-MatworkPrerequisiteLog ('Selected official Microsoft/WSL stable release ' + $asset.release + ' / ' + $asset.name)
    $destination = Join-Path $CacheDirectory $asset.name
    $reuse = $false
    if (Test-Path -LiteralPath $destination -PathType Leaf) {
        try { [void](Assert-MatworkMicrosoftMsi $destination $asset.sha256); $reuse = ((Get-Item -LiteralPath $destination).Length -eq $asset.size) } catch { $reuse = $false }
    }
    if (-not $reuse) {
        $download = Join-Path $CacheDirectory ([guid]::NewGuid().ToString('N') + '.msi')
        Invoke-WebRequest -UseBasicParsing -Uri $asset.url -OutFile $download -TimeoutSec 3600
        if ((Get-Item -LiteralPath $download).Length -ne $asset.size) { throw 'Downloaded MSI length differs from official metadata.' }
        [void](Assert-MatworkMicrosoftMsi $download $asset.sha256)
        Move-Item -LiteralPath $download -Destination $destination -Force
    }
    $pinned = Assert-MatworkMicrosoftMsi $destination $asset.sha256
    if (-not $asset.sha256) { Write-MatworkPrerequisiteLog 'Upstream did not publish a digest; valid Microsoft signature verified and local digest pinned for the elevated handoff.' }
    $powershell = Join-Path $env:SystemRoot 'System32/WindowsPowerShell/v1.0/powershell.exe'
    $scriptPath = (Resolve-Path -LiteralPath $PSCommandPath).Path
    $arguments = @('-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',$scriptPath,'-ApplyPrerequisite','-MsiPath',$destination,'-ExpectedSha',$pinned)
    $commandLine = (($arguments | ForEach-Object { ConvertTo-MatworkPrerequisiteArgument $_ }) -join ' ')
    Write-MatworkPrerequisiteLog 'Windows will request UAC permission for the verified WSL MSI and VirtualMachinePlatform feature.'
    try { $child = Start-Process -FilePath $powershell -Verb RunAs -WindowStyle Hidden -ArgumentList $commandLine -Wait -PassThru }
    catch { throw 'Windows prerequisite elevation was cancelled or could not start; no readiness claim was made.' }
    if ($child.ExitCode -notin @(0,3010)) { throw ('Elevated prerequisite stage failed with exit ' + $child.ExitCode + '. See ProgramData/MatWorkbench/prerequisites logs.') }
    Write-MatworkPrerequisiteLog ('Prerequisite installer returned ' + $child.ExitCode + '. Recheck WSL; restart only if Windows requested it. No restart was performed.')
    return $child.ExitCode
}

if ($MyInvocation.InvocationName -ne '.') {
    try { exit (Invoke-MatworkWindowsPrerequisiteSetup @PSBoundParameters) }
    catch { Write-MatworkPrerequisiteLog ('Windows prerequisite installation failed: ' + $_.Exception.Message); exit 1 }
}
