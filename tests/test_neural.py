import pytest

torch = pytest.importorskip("torch")

from silverbox.neural import Oscillator


@pytest.mark.parametrize("kind", ["free", "ph"])
@pytest.mark.parametrize("warmup", [False, True])
def test_feedthrough_and_gradients(kind, warmup):
    torch.manual_seed(42)
    model = Oscillator(kind, warmup=warmup, feedthrough=True).double()
    base = Oscillator(kind, warmup=warmup).double()
    base.load_state_dict(model.state_dict())
    assert "D" not in dict(base.named_parameters())
    u = torch.randn(3, 14, dtype=torch.float64)*.01
    y = torch.randn(3, 10, dtype=torch.float64)*.005
    with torch.no_grad():
        model.D.fill_(-.04)
        offset = model.D * (u-model.input_offset)
        expected = base(u, y-offset[:, :10]) + offset[:, 10:]
    prediction = model(u, y)
    torch.testing.assert_close(prediction, expected)
    prediction.square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.abs().max() > 0, name
    with torch.no_grad():
        gradient = model.D.grad.clone()
        def objective(d):
            model.D.fill_(d)
            return model(u, y).square().mean()
        eps = 1e-5
        approx = (objective(-.04+eps)-objective(-.04-eps))/(2*eps)
        torch.testing.assert_close(gradient, approx, atol=1e-10, rtol=1e-5)


@pytest.mark.parametrize("kind", ["free", "ph"])
def test_warmup_and_restore(kind, tmp_path):
    torch.manual_seed(5)
    model = Oscillator(kind, warmup=True)
    u = torch.randn(2, 55)*.01
    y = torch.randn(2, 50)*.005
    w = (u-model.input_offset)/model.scale
    q = (y-model.output_offset)/model.scale
    with torch.no_grad():
        state = model.initial_state(y, w[:, :50])
        start = torch.stack((q[:, 3], q[:, :4] @ model.weights), -1)
        p = model.integrate(start, w[:, 3:50])[:, -1, 1]
        torch.testing.assert_close(state, torch.stack((q[:, -1], p), -1))
        expected = model(u, y)
        assert expected.shape == (2, 5)
        torch.save(model.state_dict(), tmp_path/"weights.pt")
        restored = Oscillator(kind, warmup=True)
        restored.load_state_dict(torch.load(tmp_path/"weights.pt", weights_only=True))
        torch.testing.assert_close(restored(u, y), expected)
        torch.testing.assert_close(restored(u[:, :52], y), expected[:, :2])


def test_initial_force_restores_inside_fit_range():
    from silverbox.integration import potential_force
    torch.manual_seed(42)
    model = Oscillator("ph")
    q = torch.tensor([-3., -2., -1., 1., 2., 3.])
    with torch.no_grad():
        assert (q * potential_force(model.potential, q) < 0).all()
