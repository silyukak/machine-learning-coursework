"""Общий протокол прогноза по входу и начальному участку выхода."""
from collections.abc import Callable

import numpy as np
from nonlinear_benchmarks.error_metrics import RMSE

from .data import Record

Predict = Callable[[np.ndarray, np.ndarray], np.ndarray]


def evaluate(predict: Predict, record: Record) -> float:
    """Вернуть RMSE в мВ после инициализации, как в submission_examples/silverbox.py."""
    n = record.state_initialization_window_length
    if n is None or not 0 < n < len(record):
        raise ValueError("Не задано корректное окно инициализации")
    # Срез без copy() оставил бы доступ ко всей записи через ndarray.base.
    prediction = np.asarray(predict(record.u.copy(), record.y[:n].copy()))
    if prediction.shape != record.y.shape or not np.isfinite(prediction).all():
        raise ValueError("Нужен конечный прогноз той же длины и формы, что и V2")
    return float(1000 * RMSE(record.y[n:], prediction[n:]))
