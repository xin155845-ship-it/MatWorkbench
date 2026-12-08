#requires -Version 5.1
<#
Provision the real WSL2 runtime. Does not reboot, terminate distributions, change
their default user, or claim success before an authenticated worker health check.
WSL reference: https://learn.microsoft.com/windows/wsl/basic-commands
Exit 3010 means WSL needs host restart/configuration before this can continue.
#>
[CmdletBinding()]
param(
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$LinuxUser = 'matwork',
    [string]$LinuxPython = '/opt/matwork/venv/bin/python',
    [string]$Profile = 'matwork',
    [string]$WheelPath = '',
    [string]$ConstraintsPath = '',
    [string]$LogDirectory = '',
    [switch]$InstallDistribution
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$script:MatworkLogFile = $null

function Protect-MatworkLog([string]$Text) {
    $safe = [regex]::Replace($Text, '(?i)(https?://)[^/\s@]+@', '$1[redacted]@')
    $safe = [regex]::Replace($safe, '(?i)\bauthorization\s*:\s*bearer\s+\S+', 'Authorization: [redacted]')
    return [regex]::Replace($safe, '(?i)\b(password|api[_-]?key|authorization|(?:access[_-]?)?token)\s*[:=]\s*[^\s]+', '$1=[redacted]')
}

function Write-MatworkLog([string]$Text) {
    $safe = Protect-MatworkLog $Text
    $line = '[' + (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK') + '] ' + $safe
    Write-Host $line
    if ($script:MatworkLogFile) { Add-Content -LiteralPath $script:MatworkLogFile -Value $line -Encoding UTF8 }
}

function ConvertTo-MatworkNativeArgument([string]$Value) {
    # Windows CRT argv quoting, used only when .NET ArgumentList is unavailable.
    # This is native-process quoting; no shell is used to interpret these values.
    # wsl.exe's option parser does not accept gratuitous quoting of simple
    # switches on every Windows build. Leave safe single tokens unchanged.
    if ($Value -and $Value -notmatch '[\s"]') { return $Value }
    $escaped = [regex]::Replace($Value, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return '"' + $escaped + '"'
}

function Get-MatworkWslExecutable {
    $command = Get-Command wsl.exe -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    return $null
}

function Get-MatworkProcessEncoding([byte[]]$Bytes) {
    # Redirected WSL management output may be UTF-16LE without a BOM, while
    # Linux --exec and Python write UTF-8. Inspect bytes before any text decode.
    $sample = [Math]::Min(200, $Bytes.Length)
    if (($Bytes.Length -ge 2 -and $Bytes[0] -eq 255 -and $Bytes[1] -eq 254) -or
        ($sample -gt 0 -and [Array]::IndexOf($Bytes, [byte]0, 0, $sample) -ge 0)) {
        return [Text.Encoding]::Unicode
    }
    return [Text.Encoding]::UTF8
}

function Add-MatworkProcessText($Channel, [byte[]]$Bytes, [int]$Count, [bool]$Final, $Captured) {
    if ($null -eq $Channel.Decoder) {
        if ($Count -gt 0) { $Channel.Sniff.Write($Bytes, 0, $Count) }
        # Accumulate a short prefix so a one-byte read cannot hide UTF-16LE.
        if (-not $Final -and $Channel.Sniff.Length -lt 200) { return }
        $Bytes = $Channel.Sniff.ToArray()
        $Count = $Bytes.Length
        $Channel.Decoder = (Get-MatworkProcessEncoding $Bytes).GetDecoder()
        $Channel.Sniff.Dispose()
    }
    $characters = New-Object char[] ($Count + 2)
    $length = $Channel.Decoder.GetChars($Bytes, 0, $Count, $characters, 0, $Final)
    if ($length -gt 0) { [void]$Channel.PendingText.Append($characters, 0, $length) }
    $text = $Channel.PendingText.ToString()
    $parts = $text.Split([char]10)
    $complete = $parts.Length - 1
    for ($index = 0; $index -lt $complete; $index++) {
        $line = $parts[$index].TrimEnd([char]13).TrimStart([char]0xfeff)
        [void]$Captured.AppendLine($line)
        if ($line) { Write-MatworkLog $line }
    }
    [void]$Channel.PendingText.Clear()
    if ($Final) {
        $last = $parts[$parts.Length - 1].TrimEnd([char]13).TrimStart([char]0xfeff)
        if ($last) { [void]$Captured.AppendLine($last); Write-MatworkLog $last }
    } else {
        [void]$Channel.PendingText.Append($parts[$parts.Length - 1])
    }
}

function Invoke-MatworkProcess {
    param([string]$Executable, [string[]]$Arguments, [int]$TimeoutSeconds = 30)
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Executable
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.CreateNoWindow = $true
    if ($info.PSObject.Properties.Name -contains 'ArgumentList') {
        foreach ($argument in $Arguments) { $info.ArgumentList.Add($argument) }
    } else {
        $info.Arguments = (($Arguments | ForEach-Object { ConvertTo-MatworkNativeArgument $_ }) -join ' ')
    }
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $info
    $channels = @()
    try {
        if (-not $process.Start()) { throw 'Native process did not start.' }
        foreach ($stream in @($process.StandardOutput.BaseStream, $process.StandardError.BaseStream)) {
            $buffer = New-Object byte[] 8192
            $channels += [pscustomobject]@{Stream=$stream; Buffer=$buffer; Pending=$stream.ReadAsync($buffer, 0, $buffer.Length);
                Decoder=$null; Sniff=(New-Object IO.MemoryStream); PendingText=(New-Object Text.StringBuilder)}
        }
        $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
        $captured = New-Object System.Text.StringBuilder
        while (@($channels | Where-Object { $null -ne $_.Pending }).Count -gt 0 -or -not $process.HasExited) {
            $progressed = $false
            foreach ($channel in $channels) {
                if ($null -ne $channel.Pending -and $channel.Pending.IsCompleted) {
                    $count = $channel.Pending.GetAwaiter().GetResult()
                    Add-MatworkProcessText $channel $channel.Buffer $count ($count -eq 0) $captured
                    $channel.Pending = if ($count -eq 0) { $null } else { $channel.Stream.ReadAsync($channel.Buffer, 0, $channel.Buffer.Length) }
                    $progressed = $true
                }
            }
            if ([DateTime]::UtcNow -ge $deadline) {
                # Only the client process is stopped. Never terminate the VM.
                if (-not $process.HasExited) { $process.Kill(); $process.WaitForExit() }
                foreach ($channel in $channels) {
                    if ($null -ne $channel.Pending) {
                        Add-MatworkProcessText $channel ([byte[]]@()) 0 $true $captured
                    }
                }
                Write-MatworkLog 'Operation timed out. Linux package work may still be running; check the runtime before retrying.'
                return [pscustomobject]@{ ExitCode = 124; Output = $captured.ToString().Trim(); TimedOut = $true }
            }
            if (-not $progressed) { Start-Sleep -Milliseconds 25 }
        }
        $process.WaitForExit()
        return [pscustomobject]@{ ExitCode = $process.ExitCode; Output = $captured.ToString().Trim(); TimedOut = $false }
    } finally {
        foreach ($channel in $channels) {
            $channel.Stream.Dispose()
            $channel.Sniff.Dispose()
        }
        $process.Dispose()
    }
}

function Find-MatworkWheel([string]$Requested) {
    if ($Requested) {
        $resolved = (Resolve-Path -LiteralPath $Requested).Path
        if (-not (Test-Path -LiteralPath $resolved -PathType Leaf) -or $resolved -notmatch 'matworkbench-[^\\/]+\.whl$') {
            throw 'WheelPath must refer to the bundled matworkbench wheel.'
        }
        return $resolved
    }
    $roots = @((Join-Path $PSScriptRoot '../wheels'), (Join-Path $PSScriptRoot '../resources/wheels'), (Join-Path $PSScriptRoot '../dist'))
    $found = @($roots | Where-Object { Test-Path -LiteralPath $_ -PathType Container } | ForEach-Object {
        Get-ChildItem -LiteralPath $_ -Filter 'matworkbench-*.whl' -File
    } | Select-Object -ExpandProperty FullName -Unique)
    if ($found.Count -ne 1) { throw 'Exactly one bundled wheel is required. Supply -WheelPath explicitly.' }
    return $found[0]
}

function ConvertTo-MatworkLinuxPath([string]$Wsl, [string]$Distro, [string]$WindowsPath) {
    $result = Invoke-MatworkProcess -Executable $Wsl -Arguments @('--distribution', $Distro, '--user', 'root', '--exec', 'wslpath', '-a', '-u', $WindowsPath)
    if ($result.ExitCode -ne 0 -or -not $result.Output.StartsWith('/')) { throw 'Cannot map the installer path into WSL.' }
    return $result.Output.Trim()
}

function Invoke-MatworkWindowsPrerequisite([string]$LogDirectory) {
    $helper = Join-Path $PSScriptRoot 'setup_windows_prerequisite.ps1'
    if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) { throw 'The signed-package prerequisite helper is missing from this installation.' }
    $powershell = Join-Path $env:SystemRoot 'System32/WindowsPowerShell/v1.0/powershell.exe'
    $result = Invoke-MatworkProcess -Executable $powershell -Arguments @('-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',$helper,'-LogDirectory',$LogDirectory) -TimeoutSeconds 7200
    if ($result.ExitCode -notin @(0,3010)) { throw 'Windows WSL prerequisite installation did not complete; see the prerequisite log.' }
    return $result.ExitCode
}

function Invoke-MatworkRuntimeSetup {
    [CmdletBinding()]
    param(
        [string]$Distribution = 'Ubuntu-24.04', [string]$LinuxUser = 'matwork',
        [string]$LinuxPython = '/opt/matwork/venv/bin/python', [string]$Profile = 'matwork',
        [string]$WheelPath = '', [string]$ConstraintsPath = '', [string]$LogDirectory = '',
        [switch]$InstallDistribution
    )
    if ($Distribution -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$') { throw 'Unsupported distribution name.' }
    if ($LinuxUser -notmatch '^[a-z_][a-z0-9_-]{0,30}$' -or $LinuxUser -eq 'root') { throw 'LinuxUser must be a safe non-root Linux account name.' }
    if ($Profile -notmatch '^[A-Za-z0-9_-]{1,64}$') { throw 'Invalid AiiDA profile name.' }
    if ($LinuxPython -notmatch '^/opt/matwork/[A-Za-z0-9._-]+/bin/python$') { throw 'LinuxPython must use /opt/matwork/<environment>/bin/python.' }
    if (-not $LogDirectory) {
        $base = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { [IO.Path]::GetTempPath() }
        $LogDirectory = Join-Path $base 'MatWorkbench/logs'
    }
    New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
    $script:MatworkLogFile = Join-Path $LogDirectory ('runtime-setup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + $PID + '.log')
    Write-MatworkLog ('Starting runtime setup for ' + $Distribution + ' / ' + $LinuxUser + '. No automatic restart will be performed.')
    $wsl = Get-MatworkWslExecutable
    if (-not $wsl) {
        if ($InstallDistribution) { [void](Invoke-MatworkWindowsPrerequisite $LogDirectory) }
        Write-MatworkLog 'WSL executable is unavailable. Complete the Windows prerequisite, restart only if requested, then recheck.'
        return 3010
    }
    $status = Invoke-MatworkProcess -Executable $wsl -Arguments @('--status')
    if ($status.ExitCode -ne 0) {
        if ($InstallDistribution) {
            Write-MatworkLog 'WSL is not ready. Requesting the verified Microsoft Windows prerequisite installer.'
            [void](Invoke-MatworkWindowsPrerequisite $LogDirectory)
        }
        Write-MatworkLog 'WSL prerequisites are not yet confirmed. Recheck virtualization/features and restart only if Windows requested it, then run setup again.'
        return 3010
    }
    $listing = Invoke-MatworkProcess -Executable $wsl -Arguments @('--list', '--quiet')
    if ($listing.ExitCode -ne 0) { Write-MatworkLog 'Cannot enumerate WSL distributions.'; return 3010 }
    $names = @($listing.Output -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if ($names -notcontains $Distribution) {
        if (-not $InstallDistribution) {
            Write-MatworkLog ('Distribution is not installed. Retry with -InstallDistribution to authorize installing ' + $Distribution + '.')
            return 3010
        }
        $install = Invoke-MatworkProcess -Executable $wsl -Arguments @('--install', '--distribution', $Distribution, '--no-launch') -TimeoutSeconds 1800
        if ($install.ExitCode -ne 0) { Write-MatworkLog 'Distribution installation has not completed. Complete host prerequisites/restart and retry.'; return 3010 }
    }
    $verbose = Invoke-MatworkProcess -Executable $wsl -Arguments @('--list', '--verbose')
    $distroPattern = '^\s*\*?\s*' + [regex]::Escape($Distribution) + '\s+.*\s+2\s*$'
    if ($verbose.ExitCode -ne 0 -or -not (@($verbose.Output -split "`r?`n" | Where-Object { $_ -match $distroPattern }).Count)) {
        Write-MatworkLog 'The selected distribution is not confirmed as WSL2. Back up existing data before manually converting it; no conversion was performed.'
        return 3010
    }
    $probe = Invoke-MatworkProcess -Executable $wsl -Arguments @('--distribution', $Distribution, '--user', 'root', '--exec', '/usr/bin/id', '-u')
    if ($probe.ExitCode -ne 0 -or $probe.Output.Trim() -ne '0') {
        Write-MatworkLog 'The selected distribution cannot yet execute its root setup phase. Complete the WSL prerequisite/restart and retry.'
        return 3010
    }
    $wheel = Find-MatworkWheel $WheelPath
    $linuxWheel = ConvertTo-MatworkLinuxPath $wsl $Distribution $wheel
    $shellSource = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'setup_runtime.sh')).Path
    $linuxScript = ConvertTo-MatworkLinuxPath $wsl $Distribution $shellSource
    $linuxConstraints = ''
    if (-not $ConstraintsPath) {
        $bundledConstraints = Join-Path $PSScriptRoot 'runtime-constraints.txt'
        if (Test-Path -LiteralPath $bundledConstraints -PathType Leaf) {
            $ConstraintsPath = $bundledConstraints
            Write-MatworkLog 'Using bundled runtime dependency constraints.'
        }
    }
    if ($ConstraintsPath) { $linuxConstraints = ConvertTo-MatworkLinuxPath $wsl $Distribution ((Resolve-Path -LiteralPath $ConstraintsPath).Path) }
    $venv = $LinuxPython.Substring(0, $LinuxPython.Length - '/bin/python'.Length)
    foreach ($stage in @('account', 'preflight', 'system', 'user')) {
        $account = if ($stage -in @('account', 'system')) { 'root' } else { $LinuxUser }
        Write-MatworkLog ('Runtime stage: ' + $stage)
        $arguments = @('--distribution', $Distribution, '--user', $account, '--exec', '/bin/bash', $linuxScript,
                       '--stage', $stage, '--owner', $LinuxUser, '--venv', $venv, '--wheel', $linuxWheel, '--profile', $Profile)
        if ($linuxConstraints) { $arguments += @('--constraints', $linuxConstraints) }
        $result = Invoke-MatworkProcess -Executable $wsl -Arguments $arguments -TimeoutSeconds 3600
        if ($result.ExitCode -ne 0) { Write-MatworkLog ('Runtime stage failed: ' + $stage + ' (exit ' + $result.ExitCode + '). Setup is incomplete.'); return 1 }
    }
    $health = Invoke-MatworkProcess -Executable $wsl -Arguments @('--distribution', $Distribution, '--user', $LinuxUser, '--exec', $LinuxPython, '-m', 'matwork.aiida_worker', '--profile', $Profile, 'health') -TimeoutSeconds 45
    $markers = @($health.Output -split "`r?`n" | Where-Object { $_.StartsWith('MATWORK_JSON:') })
    if ($health.ExitCode -ne 0 -or -not $markers.Count) { Write-MatworkLog 'Worker did not return verifiable health evidence; setup is incomplete.'; return 1 }
    $report = $markers[-1].Substring('MATWORK_JSON:'.Length) | ConvertFrom-Json
    if (-not ($report.PSObject.Properties.Name -contains 'ready') -or $report.ready -ne $true) {
        Write-MatworkLog 'Worker health is not ready. Review the stage log; numerical readiness has not been claimed.'
        return 1
    }
    Write-MatworkLog 'Runtime bootstrap and worker health checks passed. No material calculation or scientific accuracy validation was performed.'
    return 0
}

if ($MyInvocation.InvocationName -ne '.') {
    try { exit (Invoke-MatworkRuntimeSetup @PSBoundParameters) }
    catch { Write-MatworkLog ('Runtime setup failed: ' + $_.Exception.Message); exit 1 }
}
