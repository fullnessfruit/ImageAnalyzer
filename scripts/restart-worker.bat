@echo off
setlocal
if not defined UV_THREADPOOL_SIZE for /f "usebackq delims=" %%T in (`node scripts\vision-node.cjs --print-pool-size`) do set "UV_THREADPOOL_SIZE=%%T"
:run
call :worker %*
echo [%date% %time%] Worker exited with code %errorlevel%. Retrying in 10 minutes. Close this window to stop.
powershell.exe -NoProfile -NonInteractive -Command "Start-Sleep -Seconds 600"
if errorlevel 1 exit /b 1
goto run

:worker
call npm run build
if errorlevel 1 exit /b %errorlevel%
set "runtime="
for /f "usebackq delims=" %%N in (`node scripts\vision-node.cjs --print-runtime`) do set "runtime=%%N"
if not defined runtime exit /b 1
REM Keep cmd waiting on the actual worker if a Node update closes npm or node.exe.
"%runtime%" server\dist\worker.js %*
exit /b %errorlevel%
