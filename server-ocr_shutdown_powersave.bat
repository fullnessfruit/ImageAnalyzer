@echo off
setlocal
call "%~dp0server-ocr_shutdown.bat" --power-save
exit /b %errorlevel%
