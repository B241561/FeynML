@echo off
REM Builds dist\FeynML-Setup-<version>.exe from dist\FeynML_Portable\FeynML.exe.
REM Called by "build.bat installer"; can also be run on its own after a build.
REM No ( ) blocks: variables set inside a block are not visible within it.
setlocal
for /f %%v in ('python -c "from webapp.version import __version__; print(__version__)"') do set "FEYNML_VERSION=%%v"
if not defined FEYNML_VERSION echo ERROR: could not read webapp\version.py
if not defined FEYNML_VERSION exit /b 1
if not exist "dist\FeynML_Portable\FeynML.exe" echo ERROR: dist\FeynML_Portable\FeynML.exe not found. Run build.bat first.
if not exist "dist\FeynML_Portable\FeynML.exe" exit /b 1
set "ISCC_EXE="
where iscc >nul 2>&1 && set "ISCC_EXE=iscc"
if not defined ISCC_EXE if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC_EXE if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC_EXE echo ERROR: Inno Setup 6 (ISCC.exe) not found. Install it from https://jrsoftware.org/isinfo.php
if not defined ISCC_EXE exit /b 1
echo Building installer for FeynML %FEYNML_VERSION%...
"%ISCC_EXE%" /DAppVersion=%FEYNML_VERSION% installer\FeynML.iss
if errorlevel 1 echo ERROR: Installer build failed
if errorlevel 1 exit /b 1
echo Installer: dist\FeynML-Setup-%FEYNML_VERSION%.exe
exit /b 0
