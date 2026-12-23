"""Авторегрессии второго порядка с измеряемым внешним воздействием."""
from dataclasses import dataclass

import numpy as np

from .data import Record


@dataclass(frozen=True)
class ARX:
    bias: float
    y1: float
    y2: float
    u0: float
    u1: float
    u2: float
    cubic_y1: float = 0.0

    def predict(self, u: np.ndarray, history: np.ndarray) -> np.ndarray:
        """После истории используем только собственные предыдущие выходы."""
        if u.ndim != 1 or history.ndim != 1 or not 2 <= len(history) < len(u):
            raise ValueError("Для прогноза нужны два предыдущих измерения и будущий вход")
        y = np.empty(len(u))
        y[:len(history)] = history
        forcing = (self.bias + self.u0 * u[2:] + self.u1 * u[1:-1] + self.u2 * u[:-2])
        with np.errstate(over="raise", invalid="raise"):
            for t in range(len(history), len(u)):
                y[t] = forcing[t-2] + self.y1 * y[t-1] + self.y2 * y[t-2]
                if self.cubic_y1:
                    y[t] += self.cubic_y1 * y[t-1]**3
        return y


def fit(train: Record, *, cubic: bool) -> ARX:
    """МНК для одношагового прогноза, с кубическим членом для NARX."""
    u, y = train.u, train.y
    columns = [np.ones(len(y)-2), y[1:-1], y[:-2], u[2:], u[1:-1], u[:-2]]
    if cubic:
        columns.append(y[1:-1]**3)
    weights, _, rank, _ = np.linalg.lstsq(np.column_stack(columns), y[2:], rcond=None)
    if rank != len(columns):
        raise ValueError("Недостаточно независимых данных для определения коэффициентов")
    return ARX(*weights.tolist())
