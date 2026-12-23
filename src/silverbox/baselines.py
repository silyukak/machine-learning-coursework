"""Обучение двух фиксированных моделей и сохранение результатов."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from .data import INIT, MAT_SHA256, load, validation_split
from .evaluation import evaluate
from .models import fit


def run(test: bool, output: Path, *, track: bool = False) -> None:
    if track:
        try:
            from .tracking import log_result
        except ModuleNotFoundError as exc:
            if exc.name != "mlflow":
                raise
            raise SystemExit("Для --track используйте uv run --locked --extra tracking") from exc

    train, tests = load()
    stage = "test" if test else "validation"
    if test:
        records = tests
    else:
        train, validation = validation_split(train)
        records = {"validation": validation}

    output.mkdir(parents=True, exist_ok=True)
    for name in ("arx", "narx"):
        start = perf_counter()
        model = fit(train, cubic=name == "narx")
        fit_seconds = perf_counter() - start
        scores = {key: evaluate(model.predict, data) for key, data in records.items()}
        result = {
            "stage": stage,
            "model": name,
            "mat_sha256": MAT_SHA256,
            "train_samples": len(train),
            "initialization_samples": INIT,
            "fit_seconds": fit_seconds,
            "weights": asdict(model),
            "rmse_mv": scores,
        }
        path = output / f"{stage}_{name}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if track:
            print("MLflow run", log_result(path, result))
        print(name.upper(), " ".join(f"{key}={value:.3f} mV" for key, value in scores.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Подгонка на всём train и три официальных теста")
    parser.add_argument("--output", type=Path, default=Path("results/baselines"))
    parser.add_argument("--track", action="store_true", help="Записать результаты в локальный MLflow")
    args = parser.parse_args()
    run(args.test, args.output, track=args.track)


if __name__ == "__main__":
    main()
