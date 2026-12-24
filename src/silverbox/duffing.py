"""Параметрический Дуффинг. Внешние сигналы в В, время модели в отсчётах."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from .data import INIT, MAT_SHA256, Record, load, validation_split
from .evaluation import evaluate
from .initialization import V1_OFFSET_V, centered_input, velocity_weights

SCALE = .1  # 100 мВ для обоих каналов


@dataclass(frozen=True)
class Duffing:
    a: float = .46
    beta: float = .015
    c: float = .07
    b: float = .5
    output_offset: float = .0008
    length: int = 4
    degree: int = 3
    interpolation: str = "linear"
    substeps: int = 2

    def __post_init__(self):
        if self.interpolation not in ("linear", "hold") or self.substeps < 1:
            raise ValueError("Некорректная интерполяция или число подшагов")
        velocity_weights(self.length, self.degree, 1.)

    def potential(self, q):
        return self.a*q**2/2 + self.beta*q**4/4

    def acceleration(self, q, p, u):
        return -self.a*q - self.beta*q**3 - self.c*p + self.b*u

    def step(self, q, p, left, right):
        """RK4 для одного интервала. Поддерживает скаляры и батчи окон."""
        h = 1 / self.substeps
        delta = (right-left)*h if self.interpolation == "linear" else 0.
        f = self.acceleration
        for j in range(self.substeps):
            start = left + j*delta
            mid = start + delta/2
            k1 = f(q, p, start)
            v2 = p + h*k1/2
            k2 = f(q + h*p/2, v2, mid)
            v3 = p + h*k2/2
            k3 = f(q + h*v2/2, v3, mid)
            v4 = p + h*k3
            k4 = f(q + h*v3, v4, start + delta)
            q = q + h/6*(p + 2*v2 + 2*v3 + v4)
            p = p + h/6*(k1 + 2*k2 + 2*k3 + k4)
        return q, p

    def future(self, u, history):
        """Ось времени последняя. Начальное состояние в конце истории."""
        n = history.shape[-1]
        if n < self.length or n >= u.shape[-1] or u.shape[:-1] != history.shape[:-1]:
            raise ValueError("Недостаточная история или несовместимые окна")
        z = (history[..., -self.length:] - self.output_offset)/SCALE
        q = z[..., -1]
        p = z @ velocity_weights(self.length, self.degree, 1.)
        inputs = centered_input(u[..., n-1:])/SCALE
        if inputs.ndim == 1:  # Python-скаляры для длинного непрерывного прогона
            q, p, values = float(q), float(p), inputs.tolist()
        else:
            values = np.moveaxis(inputs, -1, 0)
        positions = []
        for left, right in zip(values, values[1:]):
            q, p = self.step(q, p, left, right)
            positions.append(q)
        return self.output_offset + SCALE*np.stack(positions, axis=-1)

    def predict(self, u, history):
        return np.concatenate([history, self.future(u, history)])


def fragments(record: Record, horizon: int):
    """Общая сетка запусков. Целевые участки соседних окон не перекрываются."""
    if horizon < 1 or len(record) < INIT + horizon:
        raise ValueError("Некорректный горизонт")
    def split(signal):
        return np.lib.stride_tricks.sliding_window_view(signal, INIT+horizon)[::horizon]
    y = split(record.y)
    return split(record.u), y[:, :INIT].copy(), y[:, INIT:]


def fit_duffing(record: Record, initial: Duffing, horizon: int):
    inputs, history, target = fragments(record, horizon)
    keys = ("a", "beta", "c", "b")

    def unpack(params):
        return replace(initial, **dict(zip(keys, map(float, params), strict=True)))

    def residual(params):
        return ((unpack(params).future(inputs, history) - target)/SCALE).ravel()

    result = least_squares(residual, [getattr(initial, k) for k in keys],
                           bounds=([0., 0., 0., 0.], [1., .1, .5, 2.]),
                           x_scale="jac", max_nfev=40)
    if not result.success or result.active_mask.any():
        raise RuntimeError(f"Проверить сходимость или границы поиска: {result.message}, {result.active_mask}")
    return unpack(result.x), result.nfev, len(target), float(SCALE*1000*np.sqrt(np.mean(result.fun**2)))


def run(train, initial, horizon):
    fit, val = validation_split(train)
    start = perf_counter()
    model, nfev, count, train_error = fit_duffing(fit, initial, horizon)
    duration = perf_counter() - start
    inputs, past, target = fragments(val, 36)
    residual = model.future(inputs, past) - target
    scores = {"validation": evaluate(model.predict, val)}
    for k in (9, 18, 36):
        scores[f"windows_{k}"] = float(1000*np.sqrt(np.mean(residual[:, :k]**2)))
    return dict(model="duffing", stage="validation", mat_sha256=MAT_SHA256,
                train_samples=len(fit), initialization_samples=INIT, fit_seconds=duration,
                initial=asdict(initial), weights=asdict(model), horizon=horizon,
                scale_v=SCALE, input_offset_v=V1_OFFSET_V, sampling_time=train.sampling_time,
                train_windows=count, nfev=nfev, train_rmse_mv=train_error, rmse_mv=scores)


def candidates():
    base = Duffing()
    for length, degree in [(2, 1), (3, 2), (4, 3), (5, 3)]:
        for horizon in (9, 18, 36):
            yield f"l{length}_d{degree}_h{horizon}", replace(base, length=length, degree=degree), horizon
    # Продолжение после пилотного сравнения горизонтов 9, 18 и 36.
    for horizon in (72, 144, 288):
        yield f"l4_d3_h{horizon}", base, horizon
    yield "raw_v2_h288", replace(base, output_offset=0.), 288
    yield "hold_h288", replace(base, interpolation="hold"), 288
    for name, changes in [("hold", dict(interpolation="hold")), ("raw_v2", dict(output_offset=0.)),
                          ("one_step", dict(substeps=1)), ("four_steps", dict(substeps=4))]:
        yield name, replace(base, **changes), 18


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/duffing"))
    parser.add_argument("--track", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    train = load()[0]
    for name, initial, horizon in candidates():
        result = run(train, initial, horizon)
        result["variant"] = name
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        if args.track:
            from .tracking import log_result
            log_result(path, result)
        print(name, result["rmse_mv"], flush=True)


if __name__ == "__main__":
    main()
