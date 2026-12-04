@echo off
rem ==========================================================================
rem  MEGN453 FEA app - double-click this file to start the app.
rem
rem  First start: creates the Python environment (.venv) and installs the
rem  packages from requirements.txt. That takes a few minutes, once.
rem  After that the app opens directly. Drag a model file (STEP, SLDPRT, STL,
rem  GEO, MSH) onto this file to open it in the app.
rem  Problems are logged in %LOCALAPPDATA%\megn453-fea\app.log
rem ==========================================================================
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv"
set "PY=%VENV%\Scripts\python.exe"
set "PYW=%VENV%\Scripts\pythonw.exe"
set "STAMP=%VENV%\fea-requirements.txt"

if exist "%PY%" goto check_packages

echo Setting up the FEA app for the first time. This takes a few minutes...
echo.
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -m venv "%VENV%"
) else (
    python -m venv "%VENV%"
)
if not exist "%PY%" goto no_python

:check_packages
rem reinstall only when requirements.txt changed since the last install
if not exist "%STAMP%" goto install
fc /b "requirements.txt" "%STAMP%" >nul 2>nul
if errorlevel 1 goto install
goto launch

:install
echo Installing the packages the FEA app needs...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto install_failed
copy /y "requirements.txt" "%STAMP%" >nul

:launch
if defined FEA_APP_NO_LAUNCH exit /b 0
start "" "%PYW%" -m fea.gui.app %*
exit /b 0

:no_python
echo.
echo Could not find Python. Install Python 3.10 or newer from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH", then double-click this file again.
pause
exit /b 1

:install_failed
echo.
echo Installing the packages failed - see the messages above.
echo Check the internet connection and double-click this file again.
pause
exit /b 1
