@echo off
setlocal enabledelayedexpansion
title Webcam Heart Rate Monitor

cd /d "%~dp0"

if "%HR_PORT%"=="" set "HR_PORT=8000"
if "%HR_HOST%"=="" set "HR_HOST=127.0.0.1"

echo ==================================================
echo   Webcam Heart Rate Monitor - Startup
echo ==================================================

REM 1. Check Python installation
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

REM 2. Create virtual environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Creating virtual environment in .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

REM 3. Activate virtual environment
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

REM 4. Install dependencies only if needed
python -c "import fastapi, uvicorn, cv2, numpy; assert hasattr(cv2, 'CascadeClassifier')" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing dependencies from requirements.txt...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
) else (
    echo [OK] Dependencies already installed.
)

REM 5. Check for port conflict
netstat -ano | findstr ":%HR_PORT% " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [ERROR] Port %HR_PORT% is already in use.
    echo Close the other application or set HR_PORT to another port.
    pause
    exit /b 1
)

REM 6. Start backend in background and wait until ready
echo [INFO] Starting backend on http://%HR_HOST%:%HR_PORT% ...
start "HeartRateBackend" /min cmd /c "call .venv\Scripts\activate.bat && python -m backend.app > app.log 2>&1"

set /a RETRIES=0
:wait_loop
timeout /t 1 /nobreak >nul
powershell -Command "try { $r = Invoke-WebRequest -Uri 'http://%HR_HOST%:%HR_PORT%/api/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 goto server_ready
set /a RETRIES+=1
if %RETRIES% geq 20 (
    echo [ERROR] Backend did not become ready in time. Check app.log for details.
    pause
    exit /b 1
)
goto wait_loop

:server_ready
echo [OK] Backend is ready!
echo [INFO] Opening http://%HR_HOST%:%HR_PORT% in your default browser...
start "" "http://%HR_HOST%:%HR_PORT%"

echo.
echo ==================================================
echo   Application is running at http://%HR_HOST%:%HR_PORT%
echo   Logs are saved to app.log
echo   Press any key to stop the server and exit.
echo ==================================================
pause >nul

echo [INFO] Shutting down backend...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%HR_PORT% " ^| findstr "LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
)
echo [OK] Stopped.
endlocal
