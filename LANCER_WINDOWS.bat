@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import cv2, numpy, tensorflow, mediapipe" >nul 2>&1 || (
  "%PY%" -m pip install -r requirements.txt || goto fail
)
"%PY%" alphabet.py %* || goto fail
exit /b 0
:fail
echo Check Python 3.11, dependencies and camera access.
pause
exit /b 1
