@echo off
rem Creates (or repairs) the desktop and Start menu shortcuts of AIGAIKAN Trainer.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\create_shortcut.ps1"
if errorlevel 1 (
  echo Shortcut creation failed.
  pause
  exit /b 1
)
pause
