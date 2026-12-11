@echo off
REM Follow the running worker's audit log in a visible window without restarting it.
cd /d "%~dp0"
if errorlevel 1 exit /b 1
title ImageAnalyzer worker status
:watch
node scripts\worker-status.cjs --watch
echo [%date% %time%] Status viewer exited with code %errorlevel%. Retrying in 10 minutes. Close this window to stop.
powershell.exe -NoProfile -NonInteractive -Command "Start-Sleep -Seconds 600"
if errorlevel 1 exit /b 1
goto watch
