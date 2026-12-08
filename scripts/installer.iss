#ifndef BuildDir
  #error BuildDir must point to the tested PyInstaller output
#endif
#ifndef OutputDir
  #error OutputDir is required
#endif
[Setup]
AppId={{8FD551CE-4849-4969-BAF8-97DE26522E37}
AppName=MatWorkbench
AppVersion=0.6.1
AppVerName=MatWorkbench 0.6.1 科研预览版
AppPublisher=MatWorkbench Project
DefaultDirName={localappdata}\Programs\MatWorkbench
DefaultGroupName=MatWorkbench
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.19045
OutputDir={#OutputDir}
OutputBaseFilename=MatWorkbench-0.6.1-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\MatWorkbench.exe
CloseApplications=no
RestartApplications=no
SetupLogging=yes
LicenseFile=..\LICENSE
AppMutex=Local\MatWorkbench.Desktop

[Languages]
Name: "chinesesimplified"; MessagesFile: "ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "快捷方式："; Flags: unchecked

[InstallDelete]
; Only installer-owned control packages are replaced. Keep one release wheel
; after an in-place update; user projects and WSL data are outside this path.
Type: files; Name: "{app}\_internal\resources\wheels\matworkbench-*.whl"
; Versioned metadata also belongs to this application. Remove obsolete copies
; before installing the current one so dependency diagnostics have one version.
Type: filesandordirs; Name: "{app}\_internal\matworkbench-*.dist-info"

[Files]
Source: "{#BuildDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\MatWorkbench"; Filename: "{app}\MatWorkbench.exe"
Name: "{group}\用户指南"; Filename: "{app}\_internal\resources\docs\用户指南.md"
Name: "{autodesktop}\MatWorkbench"; Filename: "{app}\MatWorkbench.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\MatWorkbench"; ValueType: string; ValueName: "DataDirectory"; ValueData: "{code:GetDataDirectory}"

[Run]
Filename: "{app}\MatWorkbench.exe"; Description: "启动MatWorkbench"; Flags: nowait postinstall skipifsilent

[Code]
var
  DataPage: TInputDirWizardPage;

function GetDataDirectory(Param: String): String;
begin
  Result := DataPage.Values[0];
end;

procedure InitializeWizard();
var
  Existing: String;
begin
  Existing := ExpandConstant('{localappdata}\MatWorkbench');
  RegQueryStringValue(HKCU, 'Software\MatWorkbench', 'DataDirectory', Existing);
  DataPage := CreateInputDirPage(wpSelectDir, '选择用户数据目录',
    '项目、模型资产和日志将保存在此处',
    '建议选择空间充足的本机磁盘。此目录与程序分开，卸载程序会保留其中的数据。Linux计算环境由环境管理单独安装。',
    False, '');
  DataPage.Add('用户数据目录：');
  DataPage.Values[0] := ExpandConstant('{param:DATADIR|' + Existing + '}');
end;

function StopIdleBackend(): String;
var
  ResultCode: Integer;
  Existing: String;
begin
  Result := '';
  Existing := ExpandConstant('{app}\MatWorkbench.exe');
  if FileExists(Existing) then begin
    if not Exec(Existing, '--stop-backend', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
      Result := '无法连接旧版后台，请关闭工作台并完成队列任务后重试。'
    else if ResultCode <> 0 then
      Result := '后台仍有运行中、排队或待核对任务。请先在工作台队列中处理，然后重试安装或卸载。';
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := StopIdleBackend();
end;

function InitializeUninstall(): Boolean;
var
  Reason: String;
begin
  Reason := StopIdleBackend();
  Result := Reason = '';
  if not Result then MsgBox(Reason, mbError, MB_OK);
end;

{ User data and the Linux distribution are deliberately outside installer ownership. }

