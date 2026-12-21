@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating a local Python environment...
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 goto setup_failed
)

if not exist ".venv\.basketshift-ready" (
    echo Installing BasketShift dependencies. This may take a few minutes the first time...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto setup_failed
    type nul > ".venv\.basketshift-ready"
)

echo.
echo BasketShift is starting. This can take up to a minute the first time.
echo When you see BasketShift is ready, open http://127.0.0.1:8000
echo Keep this window open while using the app. Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto run_failed
goto end

:setup_failed
echo.
echo Setup failed. Install Python 3.10 or newer, then try again.
pause
goto end

:run_failed
echo.
echo BasketShift stopped with an error. Check the message above.
pause

:end
endlocal
