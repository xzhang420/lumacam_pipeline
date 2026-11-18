@echo off
setlocal
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Run py -3 setup_environment.py --install in the software folder first.
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -m lumacam_pipeline.launcher visualization --root "%~dp0." %*
exit /b %errorlevel%
