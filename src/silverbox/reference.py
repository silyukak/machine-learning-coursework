"""Независимая сверка ARX и PNARX с таблицей 6 и файлами MDCHAMP/nonlinear_baselines."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfiltic, lfilter

from .data import CACHE, Record, load
from .evaluation import evaluate

REVISION = "d9c4972f6bd59cfdde23a014bc57579e2af957aa"
CHECKSUMS = {
    "ARX": "6a1cea9b537745ce90b5f0a2882dadb5f6b86bdb7ae4ed9c7dc4c96410f1e129",
    "PNARX": "de060e73fffb7a17c99594251e612876c808d57f4630f78d143cb9466955b4dd",
}


@dataclass
class ReferenceModel:
    nx: int
    ny: int
    weights: np.ndarray
    u_mean: float
    u_std: float
    y_mean: float
    y_std: float

    @property
    def start(self):
        return max(self.nx - 1, self.ny)

    def predict(self, u, history):
        """Запуск с минимальной истории по коду авторов, включая прогрев до t=50."""
        s = self.start
        if len(history) < s or len(u) <= s:
            raise ValueError("Недостаточная длина истории или входа")
        x = (u - self.u_mean) / self.u_std
        y = np.empty(len(x))
        y[:s] = (history[:s] - self.y_mean) / self.y_std
        if len(self.weights) == 1:
            # Линейную рекурсию при переборе 400 пар лагов выполняет фильтр SciPy.
            b = self.weights[0, self.ny:]
            a = np.r_[1., -self.weights[0, :self.ny]]
            initial = lfiltic(b, a, y[:s][::-1], x[:s][::-1])
            y[s:] = lfilter(b, a, x[s:], zi=initial)[0]
        else:
            powers = np.arange(1, len(self.weights) + 1)[:, None]
            for t in range(s, len(x)):
                features = np.concatenate((y[t-self.ny:t][::-1], x[t+1-self.nx:t+1][::-1]))
                y[t] = np.sum(self.weights * features**powers)
        return self.y_mean + self.y_std * y


def fit_reference(train: Record, nx: int, ny: int, degree: int) -> ReferenceModel:
    """nx включает текущий вход, ny учитывает только предыдущие выходы."""
    u, y = train.u, train.y
    mu, su, my, sy = u.mean(), u.std(), y.mean(), y.std()
    x, z = (u - mu) / su, (y - my) / sy
    s = max(nx - 1, ny)
    past_y = sliding_window_view(z[:-1], ny)[s-ny:, ::-1]
    inputs = sliding_window_view(x, nx)[s+1-nx:, ::-1]
    lags = np.column_stack((past_y, inputs))
    # В реализации авторов степени умножены на обратимую треугольную
    # матрицу. Пространство МНК то же, используем мономы без перекрёстных членов.
    design = np.hstack([lags**k for k in range(1, degree+1)])
    weights = np.linalg.lstsq(design, z[s:], rcond=None)[0]
    return ReferenceModel(nx, ny, weights.reshape(degree, -1), mu, su, my, sy)


def criterion(model: ReferenceModel, val: Record) -> float:
    """Вариант AIC из src/metrics.py авторов, на валидации пропускают s точек."""
    s, k = model.start, model.weights.size
    with np.errstate(over="ignore", invalid="ignore"):
        residual = model.predict(val.u, val.y[:s])[s:] - val.y[s:]
        rss = np.sum(residual**2)
    if not np.isfinite(rss):
        return np.inf
    n = len(residual)
    return 2*k + n*np.log(rss / (n-k))


def select(train: Record) -> tuple[ReferenceModel, ReferenceModel]:
    """Повторить поиск на двух равных временных половинах без переобучения."""
    cut = len(train) // 2
    fit, val = train[:cut], train[cut:]

    def best(candidates):
        scores = ((criterion(m, val), m) for m in candidates)
        score, winner = min(scores, key=lambda pair: pair[0])
        if not np.isfinite(score):
            raise ValueError("Нет устойчивого прогноза на валидации")
        return winner

    linear = best(fit_reference(fit, nx, ny, 1)
                  for nx in range(1, 21) for ny in range(1, 21))
    poly = best(fit_reference(fit, linear.nx, linear.ny, degree) for degree in range(2, 10))
    return linear, poly


def reference_file(name: str, cache: Path = CACHE) -> Path:
    """Получить только результаты авторов, без исполнения стороннего кода."""
    path = cache / f"{name}_SB.npz"
    checksum = CHECKSUMS[name]
    if path.exists():
        content = path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/MDCHAMP/nonlinear_baselines/{REVISION}/results/{path.name}"
        with urlopen(url, timeout=60) as response:
            content = response.read()
    if sha256(content).hexdigest() != checksum:
        raise ValueError(f"Контрольная сумма {path.name} отличается от эталона")
    if not path.exists():
        cache.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    return path


def verify(name: str, model: ReferenceModel, tests: dict[str, Record], cache: Path = CACHE):
    """Сверить каждый прогноз в вольтах и три RMSE в мВ с архивом авторов."""
    scores = {}
    with np.load(reference_file(name, cache), allow_pickle=False) as ref:
        for i, label in enumerate(("multisine", "arrow_full", "arrow_no_extrapolation")):
            data = tests[label]
            pred = model.predict(data.u, data.y[:model.start])
            expected = model.y_mean + model.y_std * ref[f"test_{i}"][:, 0]
            np.testing.assert_allclose(pred[model.start:], expected, atol=1e-8, rtol=0)
            scores[label] = evaluate(model.predict, data)
            np.testing.assert_allclose(scores[label], ref["score"][i], atol=1e-6, rtol=0)
    return scores


if __name__ == "__main__":
    train, tests = load()
    for name, model in zip(("ARX", "PNARX"), select(train), strict=True):
        print(name, model.nx, model.ny, len(model.weights), verify(name, model, tests))
