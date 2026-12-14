@echo off
setlocal
set "PYTHONUTF8=1"
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\detect_local.py"
if errorlevel 1 pause
