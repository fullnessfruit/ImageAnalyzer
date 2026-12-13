@echo off
setlocal
call "%~dp0server-ocr.bat" --power-save
exit /b %errorlevel%
