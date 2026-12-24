"""Подготовка входа и начальной скорости для непрерывных моделей Silverbox."""
import math

import numpy as np

# Рабочая оценка из notebooks/02_eda.ipynb, раздел 5. Сигналы загрузчика в В.
V1_OFFSET_V = 0.006188


def centered_input(u):
    """Вернуть новый вход в вольтах. Поддерживает массив NumPy и тензор PyTorch."""
    return u - V1_OFFSET_V


def velocity_weights(length: int, degree: int, dt: float) -> np.ndarray:
    """Веса производной МНК-полинома в последней точке равномерной истории.

    Порядок от старой точки к новой. Для V2 в вольтах и dt в секундах
    history[..., -length:] @ weights даёт скорость в В/с.
    """
    if not 1 <= degree < length:
        raise ValueError("Для степени d >= 1 нужно хотя бы d + 1 измерений")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Шаг времени должен быть конечным и положительным")
    # Масштабируем время на [-1, 0]. В нуле производная равна коэффициенту при t.
    times = np.linspace(-1., 0., length)
    design = np.vander(times, degree + 1, increasing=True)
    if np.linalg.matrix_rank(design) < degree + 1:
        raise ValueError("Степень слишком высока для устойчивой оценки")
    return np.linalg.pinv(design)[1] / ((length - 1) * dt)
