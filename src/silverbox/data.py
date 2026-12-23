"""Официальное разбиение Silverbox и хронологическая валидация."""
from hashlib import file_digest
from pathlib import Path

import nonlinear_benchmarks as nb
from nonlinear_benchmarks.utilities import Input_output_data as Record
import numpy as np

CACHE = Path("data/raw")
MAT_SHA256 = "5c7413a52255af0cb4e2f93fb6903beb92b08965ba1e6ad0a6ffedfed8477ed4"
INIT = 50
TEST_SIZES = {"multisine": 21688, "arrow_full": 40475, "arrow_no_extrapolation": 32000}


def load(cache: Path = CACHE) -> tuple[Record, dict[str, Record]]:
    cache.mkdir(parents=True, exist_ok=True)
    _, mat = nb.Silverbox(dir_placement=cache, data_file_locations=True)
    with open(mat, "rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != MAT_SHA256:
            raise ValueError(f"Контрольная сумма {mat} отличается от эталона SNLS80mV")

    train, records = nb.Silverbox(dir_placement=cache)
    # В 1.0.1 у Arrow full и Multisine одинаковое поле name. Порядок задан протоколом.
    tests = dict(zip(TEST_SIZES, records, strict=True))
    for name, record in {"train": train, **tests}.items():
        size = 65062 if name == "train" else TEST_SIZES[name]
        for signal in (record.u, record.y):
            if signal.shape != (size,) or not np.isfinite(signal).all():
                raise ValueError(f"Некорректная запись {name}")
        if name != "train" and record.state_initialization_window_length != INIT:
            raise ValueError(f"Изменено окно инициализации {name}")
    return train, tests


def validation_split(train: Record) -> tuple[Record, Record]:
    """Резервируем последние 20% до построения признаков с лагами."""
    cut = len(train) * 4 // 5
    if len(train) - cut <= INIT:
        raise ValueError("Недостаточно данных для валидации")
    fit, validation = train[:cut], train[cut:]
    validation.state_initialization_window_length = INIT
    return fit, validation


if __name__ == "__main__":
    train, tests = load()
    fit, validation = validation_split(train)
    print(f"train={len(train)}, fit={len(fit)}, validation={len(validation)}")
    for label, record in tests.items():
        print(f"{label}={len(record)}, init={record.state_initialization_window_length}")
