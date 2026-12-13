; FeynML Windows installer (Inno Setup 6).
; Build:  build.bat installer        (or: ISCC /DAppVersion=2.0.0 installer\FeynML.iss)
;
; * Per-user install: no admin rights, installs to %LOCALAPPDATA%\Programs\FeynML.
; * User data (%LOCALAPPDATA%\FeynML: database, uploads, reports, logs) is NOT
;   part of the install and is kept on uninstall. The uninstaller says so.

#ifndef AppVersion
  #define AppVersion "2.0.0"   ; keep in step with webapp/version.py
#endif

[Setup]
AppId={{8E3C5B0D-6F1A-4C7B-9B7E-FE1A2D0C4D11}
AppName=FeynML
AppVersion={#AppVersion}
AppVerName=FeynML {#AppVersion}
AppPublisher=FeynML
DefaultDirName={localappdata}\Programs\FeynML
DefaultGroupName=FeynML
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=FeynML-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\FeynML.exe
CloseApplications=yes
; Code signing: see docs/SIGNING.md. Uncomment once a certificate is configured:
; SignTool=feynmlsign
; SignedUninstaller=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\FeynML_Portable\FeynML.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\USER_GUIDE.md"; DestDir: "{app}"; Flags: ignoreversion isreadme
Source: "..\RELEASE_NOTES.md"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{autoprograms}\FeynML"; Filename: "{app}\FeynML.exe"
Name: "{autodesktop}\FeynML"; Filename: "{app}\FeynML.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\FeynML.exe"; Description: "{cm:LaunchProgram,FeynML}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Only files the app may create inside its own install folder. User data in
; %LOCALAPPDATA%\FeynML is deliberately not listed, so it survives uninstall.
Type: filesandordirs; Name: "{app}\__pycache__"

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent then
    MsgBox('FeynML was removed. Your data (database, reports, uploads) was kept in:' + #13#10 +
           ExpandConstant('{localappdata}\FeynML') + #13#10 +
           'Delete that folder yourself if you no longer need it.', mbInformation, MB_OK);
end;
