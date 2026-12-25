import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mlflow")

from silverbox.extrapolation import recent, window_stats


def test_overlapping_windows_count_each_sample_once_and_clip_at_end():
    out = np.array([False, True, True, False, False, False, True])
    np.testing.assert_array_equal(recent(out, 1), out)
    np.testing.assert_array_equal(recent(out, 3), [False, True, True, True, True, False, True])


def test_window_contribution_is_per_seed():
    mask = np.array([True, False, False])
    errors = np.array([[3., 4., 0.], [0., 1., 1.]])
    stats = window_stats(mask, {"m":errors})
    assert stats["count"] == 1
    assert stats["fraction"] == 1/3
    assert stats["models"]["m"]["squared_error_share"] == [9/25, 0.]
    assert stats["models"]["m"]["rmse_mv"] == [3., 0.]
