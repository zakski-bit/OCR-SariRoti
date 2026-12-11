#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

HOST="${BACA_RETUR_HOST:-127.0.0.1}"
PORT="${BACA_RETUR_PORT:-8765}"
APP_URL="http://${HOST}:${PORT}/"
HEALTH_URL="http://${HOST}:${PORT}/api/health"

# Gunakan virtualenv lokal jika tersedia, fallback ke python3 sistem
if [[ -x "${APP_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${APP_DIR}/.venv/bin/python"
elif [[ -x "${APP_DIR}/venv/bin/python" ]]; then
  PYTHON_BIN="${APP_DIR}/venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "[ERROR] python3 tidak ditemukan. Pasang Python 3.10+ terlebih dahulu." >&2
  exit 1
fi

is_server_up() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 1 "$HEALTH_URL" >/dev/null 2>&1
  else
    "$PYTHON_BIN" -c "import urllib.request; urllib.request.urlopen('$HEALTH_URL', timeout=1)" >/dev/null 2>&1
  fi
}

echo "Menyiapkan server lokal Baca Retur 4T (${APP_URL})..."
if ! is_server_up; then
  nohup "$PYTHON_BIN" -m uvicorn server_api:app --host 0.0.0.0 --port "$PORT" > "${APP_DIR}/server_linux.log" 2>&1 &
  SERVER_PID=$!
  echo "Server dimulai (PID: ${SERVER_PID}), menunggu siap..."
  for _ in $(seq 1 30); do
    if is_server_up; then
      break
    fi
    sleep 0.5
  done
fi

if ! is_server_up; then
  echo "[ERROR] Server gagal berjalan di ${APP_URL}. Cek ${APP_DIR}/server_linux.log" >&2
  exit 1
fi

# Buka sebagai jendela aplikasi mandiri (native monitor) di Linux
BROWSER_FLAGS=("--app=${APP_URL}" "--new-window")
if [[ "${KIOSK:-0}" == "1" ]]; then
  BROWSER_FLAGS=("--kiosk" "${APP_URL}" "--noerrdialogs" "--disable-infobars")
fi

for browser in google-chrome chromium chromium-browser microsoft-edge brave-browser; do
  if command -v "$browser" >/dev/null 2>&1; then
    nohup "$browser" "${BROWSER_FLAGS[@]}" >/dev/null 2>&1 &
    exit 0
  fi
done

if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$APP_URL" >/dev/null 2>&1 &
else
  echo "Buka alamat ini di browser: ${APP_URL}"
fi
