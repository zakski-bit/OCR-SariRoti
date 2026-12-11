@echo off
title Baca Retur - Sistem Pemeriksaan Form 4T
color 0A
echo =======================================================
echo          BACA RETUR - SISTEM VERIFIKASI FORM 4T
echo       Engine OCR Dot-Matrix & Triage Operator Mandiri
echo =======================================================
echo.
cd /d "%~dp0"

echo [1/3] Memeriksa environment Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python tidak terdeteksi di PATH sistem Anda.
    echo Pastikan Python 3.10+ sudah terpasang.
    pause
    exit /b 1
)

echo [2/3] Memulai Server Lokal FastAPI (Port 8765)...
start /b python -m uvicorn server_api:app --host 0.0.0.0 --port 8765

echo [3/3] Membuka antarmuka kerja di browser...
timeout /t 2 /nobreak >nul
start http://localhost:8765/

echo.
echo =======================================================
echo   Sistem BERHASIL Dijalankan Mandiri!
echo   Alamat Web : http://localhost:8765/
echo   Database   : retur_database.db (SQLite Lokal Offline)
echo   Audit Log  : audit_trail.jsonl
echo.
echo   Tekan tombol apa saja untuk menutup launcher ini
echo   (Server tetap berjalan di latar belakang).
echo =======================================================
echo.
pause
