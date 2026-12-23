import numpy as np
import pytest
from scipy.io import loadmat

from silverbox.data import CACHE, Record, load, validation_split


def test_chronological_split():
    t = np.arange(1000)
    train = Record(t, t + 10)
    fit, val = validation_split(train)
    np.testing.assert_array_equal(fit.y, t[:800] + 10)
    np.testing.assert_array_equal(val.u, t[800:])
    assert val.state_initialization_window_length == 50
    assert train.state_initialization_window_length is None


def test_short_validation_is_rejected():
    with pytest.raises(ValueError):
        validation_split(Record(np.zeros(250), np.zeros(250)))


def test_cached_official_boundaries():
    mat = CACHE / "Silverbox/SilverboxFiles/SNLS80mV.mat"
    if not mat.exists():
        pytest.skip("Для проверки реальной записи запустите python -m silverbox.data")
    signals = loadmat(mat)
    train, tests = load()
    for record, start, end in [
        (train, 40650, 105712),
        (tests["multisine"], 105712, 127400),
        (tests["arrow_full"], 100, 40575),
        (tests["arrow_no_extrapolation"], 100, 32100),
    ]:
        np.testing.assert_array_equal(record.u, signals["V1"][0, start:end])
        np.testing.assert_array_equal(record.y, signals["V2"][0, start:end])
        assert record.sampling_time == pytest.approx(1 / 610.35)
