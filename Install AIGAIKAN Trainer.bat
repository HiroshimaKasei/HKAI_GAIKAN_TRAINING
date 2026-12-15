@echo off
rem Installs AIGAIKAN Trainer in this folder: Python environment, packages, model weights, shortcuts.
title AIGAIKAN Trainer - Install
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %*
if errorlevel 1 (
  echo.
  echo The installation did not finish. Read the messages above.
  pause
  exit /b 1
)
echo.
pause
