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
if exist "*.spec" del /q *.spec

REM Run tests
echo Running test suite...
python -m pytest tests/ -q --ignore=tests/test_explainability_engine.py
if errorlevel 1 (
    echo WARNING: Some tests failed. Continue anyway? (Y/N)
    set /p continue=
    if /i not "%continue%"=="Y" exit /b 1
)

REM Build with PyInstaller
echo Building with PyInstaller...
pyinstaller FeynML.spec --clean --noconfirm
if errorlevel 1 (
    echo ERROR: PyInstaller build failed
    exit /b 1
)

REM Create portable directory structure
echo Creating portable directory...
if not exist "dist\FeynML_Portable" mkdir "dist\FeynML_Portable"

REM Move executable
move /Y "dist\FeynML.exe" "dist\FeynML_Portable\" >nul

REM Create README
echo Creating README...
(
echo FeynML Portable Windows Edition
echo =================================
echo.
echo Quick Start:
echo 1. Double-click FeynML.exe
echo 2. The application will start in your default browser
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
cd dist
powershell -Command "Compress-Archive -Path FeynML_Portable -DestinationPath FeynML_Portable.zip -Force"
cd ..

echo.
echo ========================================
echo Build Complete!
echo ========================================
echo Output: dist\FeynML_Portable\
echo Archive: dist\FeynML_Portable.zip
echo ========================================
