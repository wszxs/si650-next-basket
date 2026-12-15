@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B demo.py --web
) else if exist "%USERPROFILE%\miniconda3\envs\pytorch\python.exe" (
  "%USERPROFILE%\miniconda3\envs\pytorch\python.exe" -B demo.py --web
) else (
  python -B demo.py --web
)
if errorlevel 1 pause

