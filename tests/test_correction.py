import numpy as np
import pytest

from silverbox.correction import analyze, errors, summarize
from silverbox.data import CACHE, INIT
from silverbox.duffing import Duffing


def test_corrected_prediction_uses_fixed_coefficients():
    x = np.arange(-8., 9.)
    stats = summarize(x, 2*x + 1, [1., 1.])
    assert stats["diagnostic_slope"] == pytest.approx(2.)
    assert stats["corrected_mv"] == pytest.approx(np.sqrt(np.mean(x**2)))


def test_no_feedback_from_targets():
    rng = np.random.default_rng(42)
    u, y = rng.normal(0, .01, (2, 200))
    e = errors(Duffing(), u, y)
    y[INIT:] += .001
    np.testing.assert_allclose(errors(Duffing(), u, y), e-1)


def test_fixed_transfer():
    path = CACHE / "Silverbox/SilverboxFiles"
    if not all((path / name).exists() for name in ("SNLS80mV.mat", "Schroeder80mV.mat")):
        pytest.skip("Требуется локальная запись Silverbox")
    results = analyze()
    assert results["validation"]["corrected_mv"] == pytest.approx(.3897496863)
    assert results["schroeder"]["n"] == 1024
    assert results["schroeder"]["corrected_mv"] == pytest.approx(.6506405378)
    for group in ("abs_input_bins", "time_blocks"):
        assert sum(row["n"] for row in results[group]) == 12963
