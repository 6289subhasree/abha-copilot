@echo off
cd /d "C:\Users\MOUSHIMI\Claude\Projects\ABHA Sandbox\abha-copilot"

echo.
echo  ===================================================
echo    ABHA Health Record Copilot - Starting up...
echo  ===================================================
echo.

:: Show GUI dialog to collect API key (avoids typing in terminal)
powershell -Command "Add-Type -AssemblyName Microsoft.VisualBasic; $k = [Microsoft.VisualBasic.Interaction]::InputBox('Enter your Groq API Key:' + [char]10 + '(Get one free at console.groq.com)', 'ABHA Copilot Setup', ''); $k | Set-Content 'api_key.tmp'"

set /p GROQ_API_KEY=<api_key.tmp
del api_key.tmp 2>nul

if "%GROQ_API_KEY%"=="" (
    echo No API key entered. Exiting.
    pause
    exit /b
)

echo  Installing Python packages (one-time, may take ~30 sec)...
pip install -r requirements.txt --quiet

echo.
echo  Starting ABHA Copilot server on http://localhost:8000
echo  (Keep this window open while using the app)
echo.

:: Open the browser after 4 seconds
start "" cmd /c "timeout /t 4 /nobreak > nul && start http://localhost:8000"

:: Run the server (keeps running in this window)
set GROQ_API_KEY=%GROQ_API_KEY%
uvicorn app:app --port 8000
