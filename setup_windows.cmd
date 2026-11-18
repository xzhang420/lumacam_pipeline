@echo off
setlocal
where py >nul 2>nul
if errorlevel 1 (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Install Python 3.10 or newer with pip/venv support, then rerun setup. No system changes were made.
    exit /b 1
  )
  python "%~dp0setup_environment.py" %*
) else (
  py -3 "%~dp0setup_environment.py" %*
)
exit /b %errorlevel%
