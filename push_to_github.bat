@echo off
cd /d "C:\Users\MOUSHIMI\Claude\Projects\ABHA Sandbox\abha-copilot"

:: Get GitHub username
powershell -Command "Add-Type -AssemblyName Microsoft.VisualBasic; $u = [Microsoft.VisualBasic.Interaction]::InputBox('Enter your GitHub username:', 'GitHub Push', ''); $u | Set-Content 'gh_user.tmp'"
set /p GH_USER=<gh_user.tmp
del gh_user.tmp 2>nul

:: Get repo name
powershell -Command "Add-Type -AssemblyName Microsoft.VisualBasic; $r = [Microsoft.VisualBasic.Interaction]::InputBox('Enter the GitHub repo name (e.g. abha-copilot):', 'GitHub Push', 'abha-copilot'); $r | Set-Content 'gh_repo.tmp'"
set /p GH_REPO=<gh_repo.tmp
del gh_repo.tmp 2>nul

if "%GH_USER%"=="" (echo No username entered. Exiting. & pause & exit /b)
if "%GH_REPO%"=="" (echo No repo name entered. Exiting. & pause & exit /b)

echo.
echo  Initialising git and pushing to github.com/%GH_USER%/%GH_REPO%...
echo.

git init
git add .
git commit -m "Initial commit: ABHA Health Record Copilot by Team Axion AI"
git branch -M main
git remote remove origin 2>nul
git remote add origin https://github.com/%GH_USER%/%GH_REPO%.git
git push -u origin main

echo.
echo  Done! Check https://github.com/%GH_USER%/%GH_REPO%
pause
