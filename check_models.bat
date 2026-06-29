@echo off
cd /d "C:\Users\MOUSHIMI\Claude\Projects\ABHA Sandbox\abha-copilot"

powershell -Command "Add-Type -AssemblyName Microsoft.VisualBasic; $k = [Microsoft.VisualBasic.Interaction]::InputBox('Enter your Gemini API Key:', 'Check Models', ''); $k | Set-Content 'api_key.tmp'"
set /p GEMINI_API_KEY=<api_key.tmp
del api_key.tmp 2>nul

python check_models.py
