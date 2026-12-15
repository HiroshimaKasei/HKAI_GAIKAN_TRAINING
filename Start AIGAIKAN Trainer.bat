@echo off
rem Starts AIGAIKAN Trainer (checks for a newer version first). Installs it when it is not installed yet.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" %*
if errorlevel 1 pause
