@echo off
setlocal
call "%~dp0server-ocr_local.bat" --power-save
exit /b %errorlevel%
