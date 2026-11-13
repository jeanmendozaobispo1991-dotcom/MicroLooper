[Setup]
AppName=Micro Looper
AppVersion=0.1.0
AppPublisher=MyPlugins
DefaultDirName={commoncf64}\VST3
DisableDirPage=yes
DisableProgramGroupPage=yes
Uninstallable=yes
CreateUninstallRegKey=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
OutputDir=installer
OutputBaseFilename=MicroLooper-Setup
Compression=lzma
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "build\MicroLooper_artefacts\Release\VST3\Micro Looper.vst3\*"; DestDir: "{commoncf64}\VST3\Micro Looper.vst3"; Flags: recursesubdirs ignoreversion
