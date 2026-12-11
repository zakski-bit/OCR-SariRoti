@echo off
title Baca Retur 4T - Qualita Indonesia
cd /d "%~dp0"

echo Menyiapkan server lokal Baca Retur 4T...
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8765/api/health | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel% neq 0 (
    start "BacaReturServer" /min cmd /c "python -m uvicorn server_api:app --host 0.0.0.0 --port 8765"
    timeout /t 3 /nobreak >nul
)

set "APP_URL=http://127.0.0.1:8765/"
if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" --app=%APP_URL%
    exit /b 0
)
if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" --app=%APP_URL%
    exit /b 0
)
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" (
    start "" "%ProgramFiles%\Google\Chrome\Application\chrome.exe" --app=%APP_URL%
    exit /b 0
)
start "" "%APP_URL%"
exit /b 0
