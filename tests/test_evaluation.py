import numpy as np
import pytest

from silverbox.data import Record
from silverbox.evaluation import evaluate


def test_only_history_is_visible_and_rmse_excludes_initialization():
    # Смешивать начальные ошибки с остатком нельзя даже при нулевом прогнозе.
    record = Record(np.arange(52), np.r_[np.ones(50), .003, .004],
                    state_initialization_window_length=50)

    def predict(u, history):
        np.testing.assert_array_equal(u, record.u)
        np.testing.assert_array_equal(history, np.ones(50))
        assert not np.shares_memory(history, record.y)
        assert not np.shares_memory(u, record.u)
        return np.zeros(len(u))

    assert evaluate(predict, record) == pytest.approx(np.sqrt(12.5))


@pytest.mark.parametrize("bad", [np.zeros((52, 1)), np.zeros(51), np.full(52, np.nan)])
def test_invalid_forecast(bad):
    record = Record(np.zeros(52), np.zeros(52), state_initialization_window_length=50)
    with pytest.raises(ValueError):
        evaluate(lambda u, history: bad, record)


def test_missing_initialization():
    with pytest.raises(ValueError):
        evaluate(lambda u, history: u, Record(np.ones(52), np.ones(52)))
