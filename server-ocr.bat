@echo off
REM Start the outbound OCR-only worker. Pass --power-save to stop spinning between inferences.
REM The battery guard applies only while discharging. It does not change inference settings.

cd /d "%~dp0"

if "%OCR_BROKER_URL%"=="" set OCR_BROKER_URL=http://ec2-35-78-169-107.ap-northeast-1.compute.amazonaws.com:3100

REM Shut down at 25 percent while on battery. Set the variable to 0 to disable.
if "%OCR_WORKER_BATTERY_SHUTDOWN_PERCENT%"=="" set OCR_WORKER_BATTERY_SHUTDOWN_PERCENT=25

call "%~dp0scripts\restart-worker.bat" --ocr-only %*
exit /b %errorlevel%
