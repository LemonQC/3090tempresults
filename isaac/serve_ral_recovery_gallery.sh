#!/usr/bin/env bash
# Serve only the dedicated local success-video gallery. No public binding.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
gallery="$checkout/unified_4090/recovery_gallery"
port="${1:-8765}"
[[ "$port" =~ ^[0-9]+$ ]] && (( port >= 1024 && port <= 65535 )) || { echo "Invalid port"; exit 2; }
mkdir -p "$gallery"
# The gallery builder uses numpy, so use the same runtime as the collector.
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
"$PYTHON" "$checkout/isaac/ral_recovery_video.py" "$gallery"
echo "Recovery gallery: http://127.0.0.1:$port/"
exec "$PYTHON" -m http.server "$port" --bind 127.0.0.1 --directory "$gallery"
