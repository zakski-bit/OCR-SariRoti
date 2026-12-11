@echo off
cd /d "%~dp0"
set "BAT_TARGET=%~dp0Jalankan_BacaRetur_Qualita.bat"
set "ICO_PATH=%~dp0assets\qualita-logo.ico"

powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $desk = [Environment]::GetFolderPath('Desktop'); $lnk = $ws.CreateShortcut((Join-Path $desk 'Baca Retur Qualita.lnk')); $lnk.TargetPath = '%BAT_TARGET%'; $lnk.WorkingDirectory = '%~dp0'; if (Test-Path '%ICO_PATH%') { $lnk.IconLocation = '%ICO_PATH%,0' }; $lnk.Description = 'Sistem Baca Retur Form 4T - Qualita Indonesia'; $lnk.Save(); Write-Host 'Shortcut Desktop berhasil dibuat dengan logo Qualita Indonesia.'"
pause
