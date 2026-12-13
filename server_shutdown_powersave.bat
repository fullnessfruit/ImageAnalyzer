@echo off
setlocal
call "%~dp0server_shutdown.bat" --power-save
exit /b %errorlevel%
