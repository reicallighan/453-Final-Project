@echo off
rem ==========================================================================
rem  MEGN453 FEA app - double-click this file to start the app.
rem
rem  First start: creates the Python environment (.venv) and installs the
rem  packages from requirements.txt. That takes a few minutes, once.
rem  After that the app opens directly. Drag a model file (STEP, SLDPRT, STL,
rem  GEO, MSH) or a saved project (.feaproj) onto this file to open it in the app.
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

rem Warm-up: run the app once, hidden (model, mesh, solve, results). On Windows with
rem Smart App Control the newly installed 3D-library files are checked the first time they
rem load and can be refused until the check finishes, so retry for up to ~80 seconds here
rem instead of failing when the app is first opened.
echo.
echo Checking the installation (Windows may take a minute to approve the new files)...
for /l %%i in (1,1,8) do (
    "%PY%" -m fea.gui.app --smoke-test --quiet >nul 2>nul && goto warm_ok
    echo   still checking, attempt %%i of 8...
    timeout /t 10 /nobreak >nul
)
echo.
echo WARNING: the installation check did not pass. The app may need a minute before it
echo starts; if it keeps failing see INSTRUCTIONS.md, section 6 (Troubleshooting).
pause
:warm_ok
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
