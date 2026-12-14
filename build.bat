@echo off
REM FeynML Portable Windows Build Script
REM =====================================

echo ========================================
echo FeynML Portable Build
echo ========================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    exit /b 1
)

REM Check if PyInstaller is available
python -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo Installing PyInstaller...
    pip install pyinstaller
    if errorlevel 1 (
        echo ERROR: Failed to install PyInstaller
        exit /b 1
    )
)

REM Clean old build
echo Cleaning old build...
if exist "build" rmdir /s /q build
if exist "dist" rmdir /s /q dist

REM Run tests
echo Running test suite...
python -m pytest -q
if errorlevel 1 (
    echo ERROR: Tests failed. Build stopped.
    exit /b 1
)

REM Build with PyInstaller
echo Building with PyInstaller...
pyinstaller FeynML.spec --clean --noconfirm
if errorlevel 1 (
    echo ERROR: PyInstaller build failed
    exit /b 1
)

REM Verify the onedir executable was created
if not exist "dist\FeynML\FeynML.exe" (
    echo ERROR: Expected executable not found: dist\FeynML\FeynML.exe
    exit /b 1
)

REM Create portable directory structure
echo Creating portable directory...
if exist "dist\FeynML_Portable" rmdir /s /q "dist\FeynML_Portable"
if exist "dist\FeynML_Portable" (
    echo ERROR: Could not remove old dist\FeynML_Portable directory
    exit /b 1
)
ren "dist\FeynML" "FeynML_Portable"
if errorlevel 1 (
    echo ERROR: Could not rename dist\FeynML to dist\FeynML_Portable
    exit /b 1
)

REM Create README
echo Creating README...
(
echo FeynML Portable Windows Edition
echo =================================
echo.
echo Quick Start:
echo 1. Double-click FeynML.exe
echo 2. FeynML opens in its own desktop window
echo 3. No installation required
echo.
echo User Data Location:
echo %%LOCALAPPDATA%%\FeynML\
echo.
echo Requirements:
echo - Windows 10 or later
echo - No Python installation required
echo.
echo For more information, see the main README.md
) > "dist\FeynML_Portable\README.txt"

REM Create ZIP
echo Creating ZIP archive...
powershell -NoProfile -Command "$ErrorActionPreference = 'Stop'; Compress-Archive -Path 'dist\FeynML_Portable' -DestinationPath 'dist\FeynML_Portable.zip' -Force"
if errorlevel 1 (
    echo ERROR: Failed to create dist\FeynML_Portable.zip
    exit /b 1
)

REM Optional Windows installer: build.bat installer  (needs Inno Setup 6)
if /I "%~1"=="installer" call installer\build_installer.bat || exit /b 1

echo.
echo ========================================
echo Build Complete!
echo ========================================
echo Output: dist\FeynML_Portable\
echo Archive: dist\FeynML_Portable.zip
echo ========================================
