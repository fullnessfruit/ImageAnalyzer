@echo off
setlocal
call "%~dp0server_local.bat" --power-save
exit /b %errorlevel%
