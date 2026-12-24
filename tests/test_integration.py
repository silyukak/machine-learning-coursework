import math

import pytest

torch = pytest.importorskip("torch")

from silverbox.integration import potential_force, rollout


@pytest.mark.parametrize("substeps", [1, 3])
@pytest.mark.parametrize("method, expected", [
    ("hold", [[0., 0., 1.], [1., 2., 2.]]),
    ("linear", [[0., .5, 2.], [1., 1.5, 1.5]]),
])
def test_integrate_input(method, expected, substeps):
    u = torch.tensor([[0., 2., 4.], [2., 0., 0.]])
    x = torch.tensor([[0.], [1.]])
    result = rollout(lambda x, v: v.unsqueeze(-1), x, u, .5,
                     interpolation=method, substeps=substeps)
    torch.testing.assert_close(result[..., 0], torch.tensor(expected))


def test_fourth_order_and_energy():
    def oscillator(x, u):
        q, p = x.unbind(-1)
        return torch.stack((p, -q), dim=-1)

    x = torch.tensor([1., 0.], dtype=torch.float64)
    u = x.new_zeros(11)
    exact = x.new_tensor([math.cos(2.), -math.sin(2.)])
    errors, drifts = [], []
    for n in (1, 2):
        states = rollout(oscillator, x, u, .2, interpolation="hold", substeps=n)
        errors.append((states[-1] - exact).norm())
        drifts.append((states.square().sum(-1) - 1).abs().max())
    assert 15 < errors[0] / errors[1] < 17
    assert drifts[1] < drifts[0] < 1e-5


def test_mixed_derivatives_through_rk4():
    def solve(x, u, weight):
        def dynamics(state, control):
            q, p = state.unbind(-1)
            force = potential_force(lambda z: weight*z**4/4, q)
            return torch.stack((p, force + control), -1)
        return rollout(dynamics, x, u, .1, interpolation="linear", substeps=2)

    args = tuple(torch.tensor(a, dtype=torch.float64, requires_grad=True)
                 for a in ([1., .1], [.2, .4, .1], .7))
    assert torch.autograd.gradcheck(solve, args)
    with torch.no_grad():
        prediction = solve(*args)
    assert not prediction.requires_grad
    torch.testing.assert_close(prediction, solve(*args))


@pytest.mark.parametrize("dt,n", [(0, 1), (float("nan"), 1), (.1, 0)])
def test_bad_step(dt, n):
    with pytest.raises(ValueError):
        rollout(lambda x, u: x, torch.ones(2), torch.ones(3), dt,
                interpolation="hold", substeps=n)
