import numpy as np
import pytest

from silverbox.initialization import centered_input, velocity_weights


def test_v1_offset_in_volts_preserves_source():
    u = np.array([.006188, .007188])
    np.testing.assert_allclose(centered_input(u), [0., .001])
    np.testing.assert_array_equal(u, [.006188, .007188])


@pytest.mark.parametrize("degree, expected", [(1, [-1., 1.]), (2, [.5, -2., 1.5])])
def test_backward_differences(degree, expected):
    np.testing.assert_allclose(velocity_weights(degree+1, degree, .5), np.array(expected)/.5)


def test_endpoint_velocity_for_batched_cubics():
    t = .2 * np.arange(-6, 1)
    y = np.stack([2 + 3*t - 4*t**3, 5 - 2*t + t**2])
    np.testing.assert_allclose(y @ velocity_weights(7, 3, .2), [3., -2.])


@pytest.mark.parametrize("args", [(3, 3, 1.), (5, 0, 1.), (5, 2, 0.), (5, 2, np.nan)])
def test_bad_stencil(args):
    with pytest.raises(ValueError):
        velocity_weights(*args)
