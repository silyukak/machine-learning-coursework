"""Обучение двух фиксированных моделей и сохранение результатов."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .data import MAT_SHA256, load, validation_split
from .evaluation import evaluate
from .models import fit


def run(test: bool, output: Path) -> None:
    train, tests = load()
    stage = "test" if test else "validation"
    if test:
        records = tests
    else:
        train, validation = validation_split(train)
        records = {"validation": validation}

    output.mkdir(parents=True, exist_ok=True)
    for name in ("arx", "narx"):
        model = fit(train, cubic=name == "narx")
        scores = {key: evaluate(model.predict, data) for key, data in records.items()}
        result = {
            "stage": stage,
            "model": name,
            "mat_sha256": MAT_SHA256,
            "train_samples": len(train),
            "weights": asdict(model),
            "rmse_mv": scores,
        }
        path = output / f"{stage}_{name}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(name.upper(), " ".join(f"{key}={value:.3f} mV" for key, value in scores.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Подгонка на всём train и три официальных теста")
    parser.add_argument("--output", type=Path, default=Path("results/baselines"))
    args = parser.parse_args()
    run(args.test, args.output)


if __name__ == "__main__":
    main()
