@echo off
REM ODEon - local launch for Windows. Double-click this file.
cd /d "%~dp0"

REM Supported Python versions: 3.10 - 3.13 (newer versions have no ready-made packages yet)
set "CHECK=import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)"

REM Remove an environment created earlier with an unsupported Python version
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "%CHECK%" >nul 2>nul || (
    echo Removing the old environment made with an unsupported Python version...
    rmdir /s /q ".venv"
  )
)

set "PY="
for %%V in (3.12 3.11 3.13 3.10) do (
  if not defined PY (
    py -%%V -c "%CHECK%" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "%CHECK%" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo.
  echo A suitable Python was not found. ODEon needs Python 3.10, 3.11, 3.12 or 3.13.
  echo Newer versions ^(3.14 and later^) do not work yet.
  echo.
  echo Install Python 3.12 - it can live next to any other Python version:
  echo   1. Open https://www.python.org/downloads/windows/
  echo   2. Find "Python 3.12.x" and download "Windows installer ^(64-bit^)".
  echo   3. On the first installer screen tick "Add python.exe to PATH", then Install Now.
  echo Then run this file again.
  echo.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating a separate Python environment in the .venv folder...
  %PY% -m venv .venv
  if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
)

if not exist ".venv\installed.flag" (
  echo.
  echo First launch: installing libraries ^(about 300 MB, 3-10 minutes^)...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 ( echo Failed to install PyTorch. Check the internet connection and try again. & pause & exit /b 1 )
  ".venv\Scripts\python.exe" -m pip install --prefer-binary -r app\requirements.txt
  if errorlevel 1 ( echo Failed to install libraries. Check the internet connection and try again. & pause & exit /b 1 )
  echo ok> ".venv\installed.flag"
)

echo.
echo Starting ODEon. The browser will open at http://127.0.0.1:7860
echo To stop the app, close this window.
echo.
".venv\Scripts\python.exe" app\app.py
pause
