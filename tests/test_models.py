import json

import numpy as np
import pytest

from silverbox.baselines import run
from silverbox.data import CACHE, Record, load, validation_split
from silverbox.evaluation import evaluate
from silverbox.models import ARX, fit


@pytest.mark.parametrize("cubic", [False, True])
def test_fit_recovers_known_recurrence(cubic):
    u = np.random.default_rng(42).normal(size=500)
    y = np.zeros_like(u)
    for t in range(2, len(y)):
        y[t] = (.01 + .4*y[t-1] - .15*y[t-2] + .2*u[t] + .1*u[t-1] - .05*u[t-2])
        if cubic:
            y[t] -= .1*y[t-1]**3
    model = fit(Record(u, y), cubic=cubic)
    np.testing.assert_allclose(model.predict(u, y[:50]), y, atol=1e-12)


def test_later_inputs_do_not_change_earlier_predictions():
    model = ARX(0, .8, -.1, 1, .2, .3)
    u = np.zeros(80)
    history = np.ones(50)
    ref = model.predict(u, history)
    u[60:] = 1
    np.testing.assert_array_equal(model.predict(u, history)[:60], ref[:60])


@pytest.mark.skipif(not (CACHE / "Silverbox/SilverboxFiles/SNLS80mV.mat").exists(),
                    reason="Требуется кэш Silverbox")
def test_reproduce_baselines(tmp_path):
    run(False, tmp_path)
    run(True, tmp_path)
    _, val = validation_split(load()[0])
    for name, expected in {
        "arx": [6.973351, 14.389203, 6.630419],
        "narx": [1.085543, 1.812393, 1.072276],
    }.items():
        result = json.loads((tmp_path / f"test_{name}.json").read_text())
        assert result["train_samples"] == 65062
        np.testing.assert_allclose(list(result["rmse_mv"].values()), expected, atol=1e-5)
        dev = json.loads((tmp_path / f"validation_{name}.json").read_text())
        assert dev["train_samples"] == 52049
        restored = ARX(**dev["weights"])
        assert evaluate(restored.predict, val) == pytest.approx(dev["rmse_mv"]["validation"])
