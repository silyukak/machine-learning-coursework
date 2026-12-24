"""Последовательная проверка заранее заданных конфигураций на валидации."""
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

from torch import nn

from .data import Record
from .training import TrainConfig, train_windows


@dataclass(frozen=True)
class Trial:
    model: str
    model_config: dict
    training: TrainConfig


def run_trials(
    trials: Iterable[Trial],
    build_model: Callable[[str, dict], nn.Module],
    train: Record,
    directory: Path,
    *,
    data_sha256: str,
    track: bool = False,
    resume: bool = False,
    before_trial: Callable[[int, Trial], bool] | None = None,
) -> list[dict]:
    """Сохранить план до старта. При численной расходимости перейти к следующей пробе."""
    plan = list(trials)
    if not plan:
        raise ValueError("Пустой список конфигураций")
    manifest = json.dumps([asdict(t) for t in plan], indent=2, allow_nan=False)
    results = []
    if resume:
        if json.loads((directory / "plan.json").read_text()) != json.loads(manifest):
            raise ValueError("План серии изменился")
        log = directory / "summary.jsonl"
        if log.exists():
            results = [json.loads(line) for line in log.read_text().splitlines()]
        for i, row in enumerate(results):
            if i >= len(plan) or row["trial"] != f"trial-{i:04d}":
                raise ValueError("Нарушена нумерация опытов")
            if row["status"] == "ok":
                saved = json.loads((directory / row["trial"] / "result.json").read_text())
                if saved["mat_sha256"] != data_sha256 or saved["rmse_mv"]["validation"] != row["rmse_mv_validation"]:
                    raise ValueError("Сохранённые результаты расходятся с журналом")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "plan.json").write_text(manifest)
    for index, trial in enumerate(plan[len(results):], start=len(results)):
        if before_trial is not None and not before_trial(index, trial):
            break
        name = f"trial-{index:04d}"
        start = perf_counter()
        try:
            result = train_windows(
                lambda: build_model(trial.model, trial.model_config),
                train, trial.training, directory / name,
                model_name=trial.model, model_config=trial.model_config,
                data_sha256=data_sha256, track=track,
            )
        except FloatingPointError as exc:
            row = {"status": "diverged", "error": str(exc)}
        else:
            row = {"status": "ok", "rmse_mv_validation": result["rmse_mv"]["validation"],
                   "best_epoch": result["best_epoch"]}
        row.update(trial=name, seconds=perf_counter() - start)
        results.append(row)
        with (directory / "summary.jsonl").open("a") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
    return results
