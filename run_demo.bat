@echo off
REM D:\PHD_NIT\XAI_HEALTHCARE_DATASET\run_demo.bat
REM Double-click to start the demo: readiness check, then the server, then the browser.
REM Research demonstration, not a diagnostic tool. Works offline.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The virtual environment .venv is missing. See README.md, section "Setup".
  pause
  exit /b 1
)
echo Running the readiness check...
".venv\Scripts\python.exe" -m app.preflight
if errorlevel 1 (
  echo.
  echo Readiness check FAILED. Fix the FAIL lines above, then run this again.
  pause
  exit /b 1
)
echo.
echo Starting the server at http://127.0.0.1:8000  (press Ctrl+C in this window to stop)
if not defined XAI_NO_BROWSER start "" cmd /c "timeout /t 5 /nobreak >nul & start "" http://127.0.0.1:8000/"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
