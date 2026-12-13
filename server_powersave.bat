@echo off
setlocal
call "%~dp0server.bat" --power-save
exit /b %errorlevel%
