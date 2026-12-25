"""Чтение локального журнала без импорта PyTorch и подключения к GPU."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

DEFAULT = Path(__file__).resolve().parents[1] / "results/neural/night01"
# Медианные порядки времени предыдущих прогретых запусков на RTX 4060, с валидацией.
SECONDS = {"ph": 220, "free": 84}


def lines(path):
    if not path.exists():
        return []
    # При одновременной записи последняя строка может быть неполной.
    return [json.loads(s) for s in path.read_text().splitlines(keepends=True)
            if s.endswith("\n") and s.strip()]


def duration(seconds):
    m, s = divmod(max(0, round(seconds)), 60)
    return f"{m//60:02}:{m%60:02}:{s:02}"


def label(t):
    direct = "D обучается" if t["model_config"]["feedthrough"] else "D=0"
    return f'{t["model"]:4}  seed {t["training"]["seed"]}  {direct}'


def render(root, now=None):
    now = time.time() if now is None else now
    clock = datetime.fromtimestamp(now).strftime("%H:%M:%S")
    if not (root/"plan.json").exists():
        return f"{clock}   План ещё не создан   {root}"
    plan = json.loads((root/"plan.json").read_text())
    rows = lines(root/"summary.jsonl")
    state = json.loads((root/"state.json").read_text()) if (root/"state.json").exists() else {}
    n, total = len(rows), len(plan)
    failed = sum(r["status"] != "ok" for r in rows)
    msg = [f'Silverbox   {clock}   {root.name}   {state.get("status", "")}',
           f'Завершено {n}/{total}   успешно {n-failed}   с ошибкой {failed}   осталось {total-n} (включая текущий)']
    times = {}
    for trial, row in zip(plan, rows):
        if row["status"] == "ok":
            times.setdefault(trial["model"], []).append(row["seconds"]/trial["training"]["epochs"])
    def estimate(t):
        cfg = t["training"]
        baseline = SECONDS[t["model"]] * (cfg["history"] + cfg["horizon"]) / (cfg["history"] + 36)
        return statistics.median(times.get(t["model"], [baseline]))*cfg["epochs"]
    if (root/"STOP").exists() and n < total:
        msg.append("Получен STOP. Новые опыты не начнутся.")
    if n < total and state.get("status") not in {"TIME_LIMIT", "INTERRUPTED", "STOPPED"}:
        trial = plan[n]
        cfg = trial["training"]
        folder = root/f"trial-{n:04d}"
        steps, epochs = lines(folder/"steps.jsonl"), lines(folder/"history.jsonl")
        last = steps[-1] if steps else {}
        step = last.get("step", 0)
        batches = cfg["batches_per_epoch"]
        msg.append(f'Опыт {n+1}/{total}   {label(trial)}   H={cfg["horizon"]}   LR {cfg["learning_rate"]}   LR физики {cfg.get("physical_lr") or "—"}')
        if (folder/"config.json").exists():
            validation = step > len(epochs)*batches and step % batches == 0
            phase = "валидация / запись" if validation else "обучение"
            msg.append(f'Эпоха {min(len(epochs)+1,cfg["epochs"])}/{cfg["epochs"]}   шаг {step}/{batches*cfg["epochs"]}   {phase}')
            if "window_rmse_mv" in last:
                msg.append(f'RMSE последних окон {last["window_rmse_mv"]:.3f} мВ   '+
                           "   ".join(f"{key}={last[key]:.5f}" for key in ("b","c","D") if key in last))
            if epochs:
                values = [h["rmse_mv_validation"] for h in epochs]
                msg.append(f'Валидация {values[-1]:.3f} мВ   лучшая {min(values):.3f} мВ')
            if (folder/"run_id.txt").exists():
                msg.append("MLflow   "+(folder/"run_id.txt").read_text().strip())
            updated = max(p.stat().st_mtime for p in folder.iterdir() if p.is_file())
            msg.append("Последняя запись "+duration(now-updated)+" назад")
        # Длинная непрерывная валидация занимает существенную часть каждой эпохи.
        remaining = sum(estimate(t) for t in plan[n:])
        if (folder/"config.json").exists():
            elapsed = max(0, now-(folder/"config.json").stat().st_mtime)
            remaining -= min(elapsed, estimate(trial))
        msg.append(f'Примерно осталось {duration(remaining)}   расчётный финиш {datetime.fromtimestamp(now+remaining):%H:%M}')
    if "deadline" in state:
        msg.append(f'Лимит серии {datetime.fromtimestamp(state["deadline"]):%d.%m %H:%M}')
    if rows:
        msg.extend(["", "Результаты   •   лучший непрерывный RMSE валидации"])
    for i, row in enumerate(rows):
        value = f'{row["rmse_mv_validation"]:.3f} мВ' if row["status"] == "ok" else row["status"]
        msg.append(f'{i+1:2}  {label(plan[i]):29}  {value:>12}   {duration(row["seconds"])}')
    return "\n".join(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--watch", action="store_true", help="Обновлять экран каждые 10 секунд")
    parser.add_argument("--both", action="store_true", help="Показать night01 и очередь night02")
    args = parser.parse_args()
    try:
        while True:
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(render(DEFAULT if args.both else args.directory), flush=True)
            if args.both:
                extra = DEFAULT.with_name("night02")
                unit = subprocess.run(["systemctl", "--user", "is-active", "silverbox-extra.service"],
                                      capture_output=True, text=True)
                print("\nСлужба silverbox-extra •", unit.stdout.strip() or "статус недоступен")
                if (extra/"plan.json").exists():
                    print(render(extra), flush=True)
                elif (extra/"STOP").exists():
                    print("night02 • очередь отменена", flush=True)
                elif unit.returncode == 0:
                    print("night02 • в очереди после night01, завершено 0/8, горизонт 72", flush=True)
            if not args.watch:
                break
            time.sleep(10)
    except KeyboardInterrupt:
        pass
