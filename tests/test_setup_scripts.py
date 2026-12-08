"""Installer protocol tests: real PowerShell/Bash parsing, mocked WSL boundary.

These tests cannot certify an installation on a host awaiting WSL restart. They
exercise the actual script orchestration without enabling Windows features or
touching a user's Linux distribution.
"""
import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PS = ROOT / "scripts" / "setup_runtime.ps1"
SH = ROOT / "scripts" / "setup_runtime.sh"
PREREQUISITE = ROOT / "scripts" / "setup_windows_prerequisite.ps1"
# Production invokes Windows PowerShell 5.1. Prefer that exact host instead of a
# tool-managed pwsh executable whose runtime may be replaced during builds.
PWSH = shutil.which("powershell.exe") or shutil.which("pwsh") or shutil.which("pwsh.exe")
def find_real_bash():
    # WindowsApps/System32 bash launchers invoke WSL rather than a local shell;
    # they are not usable while the host is installing/restarting WSL.
    candidates = [Path("C:/Program Files/Git/bin/bash.exe"), Path("C:/Program Files/Git/usr/bin/bash.exe")]
    discovered = shutil.which("bash")
    if discovered and not any(part.lower() in {"windowsapps", "system32"} for part in Path(discovered).parts):
        candidates.append(Path(discovered))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            result = subprocess.run([str(candidate), "--version"], capture_output=True, timeout=5)
            if result.returncode == 0 and b"GNU bash" in result.stdout:
                return str(candidate)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None


BASH = find_real_bash()


def ps_quote(text):
    return "'" + str(text).replace("'", "''") + "'"


def run_powershell(tmp_path, script):
    if not PWSH:
        pytest.skip("PowerShell unavailable; cannot execute Windows installer protocol")
    source = tmp_path / "installer-test.ps1"
    # BOM keeps Windows PowerShell 5.1 text decoding deterministic.
    source.write_text(script, encoding="utf-8-sig")
    completed = subprocess.run([PWSH, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(source)],
                               capture_output=True, timeout=40, encoding="utf-8", errors="replace")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    marker = next((line for line in reversed(completed.stdout.splitlines()) if line.startswith("SETUP_TEST_JSON:")), None)
    assert marker, completed.stdout + completed.stderr
    return json.loads(marker.removeprefix("SETUP_TEST_JSON:"))


def run_setup_protocol(tmp_path, scenario="success", install=False, constraints_mode="explicit"):
    fixture = tmp_path / "wheel path with spaces and $ symbols"
    fixture.mkdir()
    wheel = fixture / "matworkbench-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"protocol fixture; not installed")
    constraint = fixture / "runtime constraints.txt"
    constraint.write_text("aiida-core==2.9.3\n", encoding="utf-8")
    source = PS
    if constraints_mode != "explicit":
        # A private bundle avoids racing the parent's release constraints file.
        bundle = tmp_path / "installer bundle"
        bundle.mkdir()
        source = bundle / PS.name
        shutil.copyfile(PS, source)
        shutil.copyfile(SH, bundle / SH.name)
        if constraints_mode in {"bundled", "explicit_bundled"}:
            (bundle / "runtime-constraints.txt").write_text("aiida-core==2.9.3\n", encoding="utf-8")
    requested_constraint = "" if constraints_mode in {"bundled", "none"} else constraint
    script = r'''
. __SOURCE__
$script:Scenario = __SCENARIO__
$script:Calls = New-Object 'System.Collections.Generic.List[object]'
$script:DistributionInstalled = $false
function Get-MatworkWslExecutable {
    if ($script:Scenario -eq 'missing_wsl') { return $null }
    return 'C:\Windows\System32\wsl.exe'
}
function Invoke-MatworkProcess {
    param([string]$Executable, [string[]]$Arguments, [int]$TimeoutSeconds = 30)
    $script:Calls.Add([object]$Arguments)
    $code = 0
    $output = ''
    if ($Arguments[0] -eq '--status') {
        if ($script:Scenario -eq 'needs_restart') { $code = 1; $output = 'Virtual Machine Platform restart required' }
    } elseif ($Arguments[0] -eq '--install') {
        $script:DistributionInstalled = $true
        if ($script:Scenario -eq 'install_needs_restart') { $code = 3010 }
    } elseif ($Arguments[0] -eq '--list' -and $Arguments[1] -eq '--quiet') {
        if ($script:Scenario -in @('missing_distribution', 'install_needs_restart') -and -not $script:DistributionInstalled) { $output = 'Debian' }
        else { $output = 'Ubuntu-24.04' }
    } elseif ($Arguments[0] -eq '--list') {
        $version = if ($script:Scenario -eq 'wsl1') { '1' } else { '2' }
        $output = "NAME STATE VERSION`n* Ubuntu-24.04 Stopped $version"
    } elseif ($Arguments -contains 'wslpath') {
        $output = '/mnt/d/bundle path with spaces/' + [IO.Path]::GetFileName($Arguments[-1])
    } elseif ($Arguments -contains '/usr/bin/id') {
        if ($script:Scenario -eq 'root_cannot_boot') { $code = 1 } else { $output = '0' }
    } elseif ($Arguments -contains '--stage') {
        $stageIndex = [Array]::IndexOf($Arguments, '--stage')
        if ($script:Scenario -eq 'stage_fails' -and $Arguments[$stageIndex + 1] -eq 'system') { $code = 8 }
    } elseif ($Arguments[-1] -eq 'health') {
        $ready = if ($script:Scenario -eq 'health_fails') { 'false' } else { 'true' }
        $output = 'MATWORK_JSON:{"ready":' + $ready + ',"engines":{"qe":"/usr/bin/pw.x","lammps":"/usr/bin/lmp"}}'
    } else { throw ('Unexpected native argv: ' + ($Arguments | ConvertTo-Json -Compress)) }
    return [pscustomobject]@{ExitCode=$code;Output=$output;TimedOut=$false}
}
$params = @{WheelPath=__WHEEL__;ConstraintsPath=__CONSTRAINT__;LogDirectory=__LOGDIR__}
if (__INSTALL__) { $params.InstallDistribution = $true }
$result = Invoke-MatworkRuntimeSetup @params
$answer = @{code=$result;calls=@($script:Calls.ToArray());log=[IO.File]::ReadAllText($script:MatworkLogFile)}
Write-Output ('SETUP_TEST_JSON:' + ($answer | ConvertTo-Json -Depth 10 -Compress))
'''
    for key, value in {"__SOURCE__": ps_quote(source), "__SCENARIO__": ps_quote(scenario),
                       "__WHEEL__": ps_quote(wheel), "__CONSTRAINT__": ps_quote(requested_constraint),
                       "__LOGDIR__": ps_quote(tmp_path / "logs"), "__INSTALL__": "$true" if install else "$false"}.items():
        script = script.replace(key, value)
    return run_powershell(tmp_path, script)


def test_powershell_parser_accepts_script(tmp_path):
    result = run_powershell(tmp_path, f'''
$tokens=$null; $errors=$null
[System.Management.Automation.Language.Parser]::ParseFile({ps_quote(PS)},[ref]$tokens,[ref]$errors) | Out-Null
Write-Output ('SETUP_TEST_JSON:' + (@{{count=$errors.Count; errors=@($errors | ForEach-Object {{$_.Message}})}} | ConvertTo-Json -Compress))
''')
    assert result["count"] == 0, result


def test_bash_parser_and_embedded_python_are_valid():
    if not BASH:
        pytest.skip("Bash unavailable for installer syntax verification")
    completed = subprocess.run([BASH, "-n", str(SH)], capture_output=True, timeout=15)
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    content = SH.read_text(encoding="utf-8")
    blocks = re.findall(r"<<'PY'\n(.*?)\nPY", content, re.S)
    assert len(blocks) == 2
    for source in blocks:
        ast.parse(source)


def test_ready_runtime_orchestration_preserves_paths_users_and_stage_order(tmp_path):
    result = run_setup_protocol(tmp_path)
    assert result["code"] == 0
    stages = [call for call in result["calls"] if "--stage" in call]
    assert [call[call.index("--stage") + 1] for call in stages] == ["account", "preflight", "system", "user"]
    assert [call[call.index("--user") + 1] for call in stages] == ["root", "matwork", "root", "matwork"]
    for call in stages:
        assert call[call.index("--wheel") + 1] == "/mnt/d/bundle path with spaces/matworkbench-0.1.0-py3-none-any.whl"
        assert call[call.index("--constraints") + 1] == "/mnt/d/bundle path with spaces/runtime constraints.txt"
        assert "--exec" in call
        assert "-c" not in call
    health = result["calls"][-1]
    assert health[health.index("--user") + 1] == "matwork"
    assert "/opt/matwork/venv/bin/python" in health
    assert "No material calculation" in result["log"]


@pytest.mark.parametrize("mode,expected", [
    ("bundled", "/mnt/d/bundle path with spaces/runtime-constraints.txt"),
    ("explicit_bundled", "/mnt/d/bundle path with spaces/runtime constraints.txt"),
    ("none", None),
])
def test_runtime_uses_bundled_constraints_only_when_not_explicitly_supplied(tmp_path, mode, expected):
    result = run_setup_protocol(tmp_path, constraints_mode=mode)
    assert result["code"] == 0
    stages = [call for call in result["calls"] if "--stage" in call]
    assert len(stages) == 4
    for call in stages:
        if expected is None:
            assert "--constraints" not in call
        else:
            assert call[call.index("--constraints") + 1] == expected
    assert ("Using bundled runtime dependency constraints" in result["log"]) is (mode == "bundled")


@pytest.mark.parametrize("scenario", ["missing_wsl", "needs_restart", "missing_distribution", "wsl1", "root_cannot_boot"])
def test_unready_wsl_returns_3010_without_running_installer_stages(tmp_path, scenario):
    result = run_setup_protocol(tmp_path, scenario)
    assert result["code"] == 3010
    assert not any("--stage" in call for call in result["calls"])
    assert not any("--install" in call for call in result["calls"])


def test_explicit_distribution_install_can_continue_without_changing_default_user(tmp_path):
    result = run_setup_protocol(tmp_path, "missing_distribution", install=True)
    assert result["code"] == 0
    install = next(call for call in result["calls"] if "--install" in call)
    assert install == ["--install", "--distribution", "Ubuntu-24.04", "--no-launch"]
    assert not any(arg in {"--terminate", "--shutdown", "--set-default", "--default-user"} for call in result["calls"] for arg in call)


def test_distribution_install_pending_restart_is_never_reported_success(tmp_path):
    result = run_setup_protocol(tmp_path, "install_needs_restart", install=True)
    assert result["code"] == 3010
    assert not any("--stage" in call for call in result["calls"])


@pytest.mark.parametrize("scenario", ["stage_fails", "health_fails"])
def test_failed_package_stage_or_health_never_claims_success(tmp_path, scenario):
    result = run_setup_protocol(tmp_path, scenario)
    assert result["code"] == 1
    assert "checks passed" not in result["log"]
    if scenario == "stage_fails":
        assert not any(call[-1] == "health" for call in result["calls"])


def test_log_redaction_removes_url_credentials_and_bearer_tokens(tmp_path):
    result = run_powershell(tmp_path, f'''
. {ps_quote(PS)}
$safe = Protect-MatworkLog 'https://secret-user:secret-pass@example.org/wheel?token=secret-query Authorization: Bearer secret-bearer api_key=secret-key'
Write-Output ('SETUP_TEST_JSON:' + (@{{safe=$safe}} | ConvertTo-Json -Compress))
''')
    assert "secret-" not in result["safe"]
    assert "[redacted]" in result["safe"]


def test_native_runner_preserves_argv_without_shell_evaluation(tmp_path):
    program = tmp_path / "argv probe.py"
    program.write_text("import json,sys\nprint(json.dumps(sys.argv[1:]))\nprint('stderr evidence',file=sys.stderr)\n", encoding="utf-8")
    values = ["path with spaces", "quote\"inside", "trailing\\", "$(must-not-run); & literal"]
    arguments = ",".join(ps_quote(value) for value in [str(program), *values])
    result = run_powershell(tmp_path, f'''
. {ps_quote(PS)}
$result = Invoke-MatworkProcess -Executable {ps_quote(sys.executable)} -Arguments @({arguments}) -TimeoutSeconds 5
Write-Output ('SETUP_TEST_JSON:' + ($result | ConvertTo-Json -Compress))
''')
    assert result["ExitCode"] == 0
    lines = result["Output"].splitlines()
    decoded = next(json.loads(line) for line in lines if line.startswith("["))
    assert decoded == values
    assert "stderr evidence" in result["Output"]


def test_native_runner_timeout_is_an_explicit_failure(tmp_path):
    program = tmp_path / "slow probe.py"
    program.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    result = run_powershell(tmp_path, f'''
. {ps_quote(PS)}
$result = Invoke-MatworkProcess -Executable {ps_quote(sys.executable)} -Arguments @({ps_quote(program)}) -TimeoutSeconds 1
Write-Output ('SETUP_TEST_JSON:' + ($result | ConvertTo-Json -Compress))
''')
    assert result["ExitCode"] == 124
    assert result["TimedOut"] is True


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16-le", "utf-16"])
def test_native_runner_decodes_raw_utf8_and_utf16_channels_without_replacement(tmp_path, encoding):
    program = tmp_path / "unicode output probe.py"
    text = "native diagnostic 中文 Ω 🚀\n" * 1000
    program.write_text("import os\n" +
                       f"os.write(1, {text!r}.encode({encoding!r}))\n" +
                       "os.write(2, 'stderr 中文末尾'.encode('utf-8'))\n", encoding="utf-8")
    result = run_powershell(tmp_path, f'''
. {ps_quote(PS)}
$result = Invoke-MatworkProcess -Executable {ps_quote(sys.executable)} -Arguments @({ps_quote(program)}) -TimeoutSeconds 10
Write-Output ('SETUP_TEST_JSON:' + ($result | ConvertTo-Json -Compress))
''')
    assert result["ExitCode"] == 0
    assert result["Output"].count("native diagnostic 中文 Ω 🚀") == 1000
    assert "stderr 中文末尾" in result["Output"]
    assert "\ufffd" not in result["Output"] and "\x00" not in result["Output"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le"])
def test_incremental_native_decoder_preserves_single_byte_boundaries(tmp_path, encoding):
    import base64

    text = "prefix ASCII 中文 Ω 🚀\n" * 20 + "无换行末尾"
    encoded = base64.b64encode(text.encode(encoding)).decode("ascii")
    result = run_powershell(tmp_path, f'''
. {ps_quote(PS)}
$bytes = [Convert]::FromBase64String('{encoded}')
$channel = [pscustomobject]@{{Decoder=$null;Sniff=(New-Object IO.MemoryStream);PendingText=(New-Object Text.StringBuilder)}}
$captured = New-Object Text.StringBuilder
foreach ($byte in $bytes) {{ Add-MatworkProcessText $channel ([byte[]]@($byte)) 1 $false $captured }}
Add-MatworkProcessText $channel ([byte[]]@()) 0 $true $captured
Write-Output ('SETUP_TEST_JSON:' + (@{{output=$captured.ToString()}} | ConvertTo-Json -Compress))
''')
    assert result["output"].splitlines() == text.splitlines()
    assert "\ufffd" not in result["output"]


def test_native_runner_accepts_real_wsl_options_when_host_is_ready(tmp_path):
    executable = shutil.which("wsl.exe")
    if not executable:
        pytest.skip("WSL executable unavailable; native option integration not runnable")
    try:
        status = subprocess.run([executable, "--status"], capture_output=True, timeout=20)
        identity = subprocess.run([executable, "--distribution", "Ubuntu-24.04", "--user", "root", "--exec", "/usr/bin/id", "-u"], capture_output=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("WSL host is not ready for read-only integration")
    if status.returncode or identity.returncode:
        pytest.skip("WSL/Ubuntu-24.04 is not ready for read-only integration")
    result = run_powershell(tmp_path, f'''
. {ps_quote(PS)}
$status = Invoke-MatworkProcess -Executable {ps_quote(executable)} -Arguments @('--status') -TimeoutSeconds 20
$identity = Invoke-MatworkProcess -Executable {ps_quote(executable)} -Arguments @('--distribution','Ubuntu-24.04','--user','root','--exec','/usr/bin/id','-u') -TimeoutSeconds 20
$unicode = Invoke-MatworkProcess -Executable {ps_quote(executable)} -Arguments @('--distribution','Ubuntu-24.04','--user','root','--exec','/usr/bin/printf','%s\n','中文') -TimeoutSeconds 20
Write-Output ('SETUP_TEST_JSON:' + (@{{status=$status.ExitCode;status_output=$status.Output;identity=$identity.ExitCode;uid=$identity.Output;unicode_code=$unicode.ExitCode;unicode=$unicode.Output}} | ConvertTo-Json -Compress))
''')
    from matwork.backend.runtime import decode_output

    assert result["status"] == 0
    assert decode_output(status.stdout).strip() in result["status_output"]
    assert "\ufffd" not in result["status_output"] and "\x00" not in result["status_output"]
    assert result["identity"] == 0
    assert result["uid"].strip() == "0"
    assert result["unicode_code"] == 0 and result["unicode"] == "中文"


def test_linux_script_rejects_unsafe_profile_before_any_installation(tmp_path):
    if not BASH:
        pytest.skip("Bash unavailable")
    marker = tmp_path / "injected"
    completed = subprocess.run([BASH, str(SH), "--stage", "account", "--profile", f"bad;touch {marker}"], capture_output=True, timeout=10)
    assert completed.returncode == 64
    assert not marker.exists()


def test_windows_prerequisite_script_parses_in_production_powershell(tmp_path):
    result = run_powershell(tmp_path, f'''
$tokens=$null; $errors=$null
[System.Management.Automation.Language.Parser]::ParseFile({ps_quote(PREREQUISITE)},[ref]$tokens,[ref]$errors) | Out-Null
Write-Output ('SETUP_TEST_JSON:' + (@{{count=$errors.Count;errors=@($errors | ForEach-Object {{$_.Message}})}} | ConvertTo-Json -Compress))
''')
    assert result["count"] == 0, result


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le"])
def test_prerequisite_runner_logs_raw_unicode_from_both_channels(tmp_path, encoding):
    program = tmp_path / "prerequisite output fixture.py"
    program.write_text("import os\n" +
                       f"os.write(1, 'native prefix 中文\\n'.encode({encoding!r}))\n" +
                       "os.write(2, 'stderr 中文'.encode('utf-8'))\n", encoding="utf-8")
    log = tmp_path / "prerequisite fixture.log"
    result = run_powershell(tmp_path, f'''
. {ps_quote(PREREQUISITE)}
$script:PrerequisiteLog = {ps_quote(log)}
$code = Invoke-MatworkPrerequisiteNative {ps_quote(sys.executable)} @({ps_quote(program)})
Write-Output ('SETUP_TEST_JSON:' + (@{{code=$code;log=[IO.File]::ReadAllText({ps_quote(log)})}} | ConvertTo-Json -Compress))
''')
    assert result["code"] == 0
    assert "native prefix 中文" in result["log"] and "stderr 中文" in result["log"]
    assert "\ufffd" not in result["log"] and "\x00" not in result["log"]


@pytest.mark.parametrize("mode", ["valid", "bad_hash", "bad_signature", "wrong_publisher"])
def test_prerequisite_requires_pinned_digest_and_valid_microsoft_signer(tmp_path, mode):
    msi = tmp_path / "fixture.msi"
    msi.write_bytes(b"signature protocol fixture, not a real installer")
    import hashlib
    digest = hashlib.sha256(msi.read_bytes()).hexdigest()
    script = f'''
. {ps_quote(PREREQUISITE)}
$script:mode={ps_quote(mode)}
function Get-AuthenticodeSignature {{
    param([string]$LiteralPath)
    $certificate = [pscustomobject]@{{Subject='CN=Microsoft Corporation, O=Microsoft Corporation, C=US'}}
    $certificate | Add-Member -MemberType ScriptMethod -Name GetNameInfo -Value {{param($kind,$issuer) if($script:mode -eq 'wrong_publisher'){{return 'Different Publisher'}} return 'Microsoft Corporation'}}
    $status = if($script:mode -eq 'bad_signature'){{'NotTrusted'}}else{{'Valid'}}
    return [pscustomobject]@{{Status=$status;SignerCertificate=$certificate}}
}}
$expected = if($script:mode -eq 'bad_hash'){{'{'0' * 64}'}}else{{'{digest}'}}
$accepted=$false; $errorText=''
try {{ [void](Assert-MatworkMicrosoftMsi {ps_quote(msi)} $expected);$accepted=$true }} catch {{$errorText=$_.Exception.Message}}
Write-Output ('SETUP_TEST_JSON:' + (@{{accepted=$accepted;error=$errorText}} | ConvertTo-Json -Compress))
'''
    result = run_powershell(tmp_path, script)
    assert result["accepted"] is (mode == "valid"), result
    if mode != "valid":
        assert result["error"]


def test_prerequisite_rejects_unofficial_or_malformed_release_assets(tmp_path):
    result = run_powershell(tmp_path, f'''
. {ps_quote(PREREQUISITE)}
function Invoke-RestMethod {{
    param($Uri,$Headers,$TimeoutSec)
    return [pscustomobject]@{{draft=$false;prerelease=$false;tag_name='3.0.3';assets=@([pscustomobject]@{{name='wsl.3.0.3.0.x64.msi';browser_download_url='https://attacker.example/wsl.3.0.3.0.x64.msi';size=100;digest='sha256:{'a' * 64}'}})}}
}}
$rejected=$false
try {{ [void](Get-MatworkOfficialWslAsset) }} catch {{$rejected=$true}}
Write-Output ('SETUP_TEST_JSON:' + (@{{rejected=$rejected}} | ConvertTo-Json -Compress))
''')
    assert result["rejected"] is True


def test_elevated_prerequisite_revalidates_copy_and_disables_all_restarts(tmp_path):
    msi = tmp_path / "source with spaces.msi"
    msi.write_bytes(b"protocol fixture; never passed to real msiexec")
    protected = tmp_path / "protected fixture"
    protected.mkdir()
    result = run_powershell(tmp_path, f'''
. {ps_quote(PREREQUISITE)}
$script:verified=New-Object 'System.Collections.Generic.List[object]'
$script:calls=New-Object 'System.Collections.Generic.List[object]'
function Test-MatworkAdministrator {{return $true}}
function New-MatworkProtectedPrerequisiteDirectory {{return {ps_quote(protected)}}}
function Assert-MatworkMicrosoftMsi {{param([string]$Path,[string]$Sha);$script:verified.Add($Path);return $Sha}}
function Invoke-MatworkPrerequisiteNative {{param([string]$Executable,[string[]]$Arguments);$script:calls.Add(@{{exe=$Executable;argv=$Arguments}});return 3010}}
$code=Invoke-MatworkWindowsPrerequisiteSetup -ApplyPrerequisite -MsiPath {ps_quote(msi)} -ExpectedSha '{'a' * 64}'
Write-Output ('SETUP_TEST_JSON:' + (@{{code=$code;verified=@($script:verified.ToArray());calls=@($script:calls.ToArray())}} | ConvertTo-Json -Depth 8 -Compress))
''')
    assert result["code"] == 3010
    assert len(result["verified"]) == 2
    assert result["verified"][0] != result["verified"][1]
    assert "/NoRestart" in result["calls"][0]["argv"]
    assert "/norestart" in result["calls"][1]["argv"]
    assert "REBOOT=ReallySuppress" in result["calls"][1]["argv"]
    assert all("Restart-Computer" not in str(call) for call in result["calls"])


def test_unready_wsl_explicit_install_invokes_prerequisite_helper_and_returns_3010(tmp_path):
    result = run_powershell(tmp_path, f'''
. {ps_quote(PS)}
$script:requested=$false
function Get-MatworkWslExecutable {{return $null}}
function Invoke-MatworkWindowsPrerequisite {{param([string]$LogDirectory);$script:requested=$true;return 0}}
$code=Invoke-MatworkRuntimeSetup -InstallDistribution -LogDirectory {ps_quote(tmp_path / 'logs')}
Write-Output ('SETUP_TEST_JSON:' + (@{{code=$code;requested=$script:requested}} | ConvertTo-Json -Compress))
''')
    assert result == {"code": 3010, "requested": True}
