#!/usr/bin/env bash
# Ожидание первой службы без импорта PyTorch и без расхода лимита второй серии.
set -euo pipefail
root=$1
shift
unit=silverbox-night.service
echo "Ожидаю завершения $unit для запуска $root $*"
while true; do
    if [[ -e "$root/STOP" ]]; then
        echo "Очередь отменена через $root/STOP"
        exit 0
    fi
    code=0
    state=$(systemctl --user is-active "$unit") || code=$?
    case "$state:$code" in
        inactive:3|inactive:4) break ;;
        active:0|activating:*|deactivating:*|reloading:*) sleep 15 ;;
        *) echo "Не удалось подтвердить завершение $unit ($state, $code)" >&2; exit 1 ;;
    esac
done
# При ручной остановке или аварии первой серии не запускать обучение автоматически.
python3 -c '
import json
from pathlib import Path
status = json.loads(Path("results/neural/night01/state.json").read_text())["status"]
if status not in {"FINISHED", "TIME_LIMIT"}:
    raise SystemExit(f"night01 завершилась со статусом {status}")
'
exec bash scripts/wsl-cuda.sh -m silverbox.overnight "$root" "$@"
