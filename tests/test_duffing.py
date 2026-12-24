from dataclasses import replace

import numpy as np
import pytest

from silverbox.data import Record
from silverbox.duffing import Duffing, SCALE, fit_duffing, fragments
from silverbox.initialization import V1_OFFSET_V


def test_equilibrium_and_history():
    model = Duffing()
    u = np.full(15, V1_OFFSET_V)
    past = np.full(4, model.output_offset)
    np.testing.assert_array_equal(model.predict(u, past), np.full(15, model.output_offset))
    with pytest.raises(ValueError):
        model.predict(u, past[:3])


def test_batch_scalar_parity_and_input_timing():
    model = Duffing()
    u = np.linspace(-.01, .01, 24)
    history = np.array([-.002, .001, .002, .004])
    pred = model.predict(u, history)
    np.testing.assert_allclose(model.future(u[None], history[None])[0], pred[4:])
    u[10:] += .05
    np.testing.assert_array_equal(model.predict(u, history)[:10], pred[:10])


def test_windows_do_not_share_future_and_history():
    u = np.arange(93.)
    inputs, history, target = fragments(Record(u, u + 1), 18)
    assert inputs.shape == (2, 68)
    assert history[1, -1] == 68 and target[1, 0] == 69
    assert history.base is None
    assert target[0, -1] + 1 == target[1, 0]


def test_force_and_energy():
    model = Duffing(c=0., substeps=4)
    q, p = .7, .3
    h = 1e-6
    derivative = (model.potential(q+h) - model.potential(q-h))/(2*h)
    assert -derivative == pytest.approx(model.acceleration(q, p, 0.))
    start = model.potential(q) + p*p/2
    for _ in range(10):
        q, p = model.step(q, p, 0., 0.)
    assert model.potential(q) + p*p/2 == pytest.approx(start, abs=1e-5)


def test_recover_known_coefficients():
    # Каждый короткий контрольный фрагмент стартует из собственной истории.
    model = Duffing(a=.495, beta=.018, c=.075, b=.51)
    rng = np.random.default_rng(42)
    u = rng.normal(0., .02, 50 + 10*18)
    y = np.zeros_like(u)
    y[46:50] = SCALE*np.array([0., .6, .9, .8])
    for i in range(50, len(y), 18):
        y[i:i+18] = model.future(u[i-50:i+18], y[i-50:i])
    estimated, *_ = fit_duffing(Record(u, y), Duffing(), 18)
    for name in ('a', 'beta', 'c', 'b'):
        assert getattr(estimated, name) == pytest.approx(getattr(model, name), abs=1e-7)


@pytest.mark.parametrize("method", ["hold", "linear"])
def test_matches_torch_integrator(method):
    torch = pytest.importorskip("torch")
    from silverbox.integration import rollout
    model = replace(Duffing(), interpolation=method, substeps=3)
    def rhs(state, control):
        q, p = state.unbind(-1)
        return torch.stack((p, model.acceleration(q, p, control)), -1)
    x = torch.tensor([.7, .1], dtype=torch.float64)
    u = torch.tensor([.4, -.1], dtype=x.dtype)
    actual = model.step(*x.tolist(), *u.tolist())
    expected = rollout(rhs, x, u, 1., interpolation=method, substeps=3)
    np.testing.assert_allclose(actual, expected[-1].numpy(), atol=1e-13, rtol=0)
