#!/usr/bin/env bash
# В WSL загрузить PTX-компилятор из того же комплекта, что и драйвер GPU.
set -euo pipefail
shopt -s nullglob
drivers=(/usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1)
if (( ${#drivers[@]} != 1 )); then
    echo "Ожидался один компилятор PTX в /usr/lib/wsl/drivers, найдено ${#drivers[@]}." >&2
    exit 1
fi
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${drivers[0]%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec uv run --locked --extra neural --extra tracking python "$@"
