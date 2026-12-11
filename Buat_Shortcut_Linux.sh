#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="${APP_DIR}/Jalankan_Baca_Retur_Linux.sh"
ICON_PATH="${APP_DIR}/assets/qualita-logo.png"

chmod +x "$LAUNCHER"

DESKTOP_CONTENT="[Desktop Entry]
Version=1.0
Type=Application
Name=Baca Retur 4T
Comment=Sistem Pemeriksaan & Audit Form 4T
Exec=${LAUNCHER}
Path=${APP_DIR}
Icon=${ICON_PATH}
Terminal=false
Categories=Office;Utility;
"

mkdir -p "${HOME}/.local/share/applications"
printf "%s" "$DESKTOP_CONTENT" > "${HOME}/.local/share/applications/BacaRetur4T.desktop"
chmod +x "${HOME}/.local/share/applications/BacaRetur4T.desktop"

if [[ -d "${HOME}/Desktop" ]]; then
  printf "%s" "$DESKTOP_CONTENT" > "${HOME}/Desktop/BacaRetur4T.desktop"
  chmod +x "${HOME}/Desktop/BacaRetur4T.desktop"
fi

echo "Shortcut Baca Retur 4T berhasil dibuat di menu aplikasi dan Desktop."
