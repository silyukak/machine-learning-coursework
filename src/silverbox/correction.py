"""Перенос фиксированной поправки из ноутбука 07 без использования Arrow."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .data import CACHE, INIT, MAT_SHA256, load, validation_split
from .duffing import Duffing, SCALE
from .initialization import centered_input, velocity_weights

SCHROEDER_SHA256 = "ec5a9740a4789aa20b9d84f387424c0218e843844807b30b367c218778339fb6"


def errors(model, u, y):
    """Прогрев по первым 50 измерениям, затем единый непрерывный прогноз."""
    q = (y[:INIT] - model.output_offset)/SCALE
    w = centered_input(u)/SCALE
    last = model.length - 1
    pos = q[last]
    p = q[:last+1] @ velocity_weights(model.length, model.degree, 1.)
    out = []
    for i in range(last, len(u)-1):
        if i == INIT-1:
            pos = q[-1]
        pos, p = model.step(pos, p, w[i], w[i+1])
        if i >= INIT-1:
            out.append(pos)
    return 1000*(model.output_offset + SCALE*np.array(out) - y[INIT:])


def summarize(x, e, coef):
    def rms(a):
        return float(np.sqrt(np.mean(a*a)))

    return dict(n=len(x), diagnostic_slope=float(np.polyfit(x, e, 1)[0]),
                input_rms_mv=rms(x), correlation=float(np.corrcoef(x, e)[0, 1]),
                rmse_mv=rms(e), corrected_mv=rms(e-np.polyval(coef, x)))


def analyze():
    snapshot = json.loads(Path("results/duffing_validation.json").read_text())
    if snapshot["mat_sha256"] != MAT_SHA256:
        raise ValueError("Проверьте исходную запись")
    model = Duffing(**snapshot["runs"]["l4_d3_h288"]["weights"])
    fit, val = validation_split(load()[0])
    # Точно тот же оцениватель, что в 07, раздел 5.
    fit_e = 1000*(model.future(fit.u, fit.y[:INIT])-fit.y[INIT:])
    fit_x = 1000*centered_input(fit.u[INIT:])
    coef = np.polyfit(fit_x[90:], fit_e[90:], 1)
    x = 1000*centered_input(val.u[INIT:])
    e = errors(model, val.u, val.y)
    result = dict(coef=coef.tolist(), validation=summarize(x, e, coef))
    result["time_blocks"] = [summarize(x[g], e[g], coef)
                             for g in np.array_split(np.arange(len(x)), 4)]
    result["abs_input_bins"] = []
    for low, high in [(0, 10), (10, 20), (20, 40), (40, None)]:
        mask = abs(x) >= low
        if high is not None:
            mask &= abs(x) < high
        result["abs_input_bins"].append(dict(low_mv=low, high_mv=high,
                                             **summarize(x[mask], e[mask], coef)))
    path = CACHE / "Silverbox/SilverboxFiles/Schroeder80mV.mat"
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SCHROEDER_SHA256:
            raise ValueError("Неожиданный файл Schroeder80mV.mat")
    data = loadmat(path)
    # README.txt архива задаёт период с MATLAB-индекса 10585.
    start = 10585 - 1
    u, y = (data[key].ravel()[start-INIT:start+1024] for key in ("V1", "V2"))
    result["schroeder"] = summarize(1000*centered_input(u[INIT:]), errors(model, u, y), coef)
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
