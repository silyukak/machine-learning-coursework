import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mlflow")

from silverbox.final_eval import parallel, duffing_warm, summarize
from silverbox.neural import Oscillator
from silverbox.duffing import Duffing
from silverbox.correction import errors


@pytest.mark.parametrize("kind", ["ph", "free"])
def test_parallel_matches_independent(kind):
    torch.manual_seed(42)
    models = [Oscillator(kind, warmup=True, feedthrough=d) for d in (True, False)]
    with torch.no_grad():
        models[0].D.fill_(-.037)
        u = torch.randn(2, 90)*.02
        y = torch.randn(2, 50)*.01
        expected = torch.cat([m(u[i:i+1], y[i:i+1]) for i,m in enumerate(models)])
        torch.testing.assert_close(parallel(models, u, y), expected, atol=1e-5, rtol=1e-5)


def test_duffing_history_only():
    u, y = np.random.default_rng(42).normal(0, .002, (2, 100))
    pred = duffing_warm(Duffing(), u, y[:50])
    np.testing.assert_allclose(1000*(pred[50:]-y[50:]), errors(Duffing(), u, y))


def test_incomplete_group():
    rows = [dict(group="ph", rmse_mv={"x":v}) for v in [1, None, 2]]
    assert summarize(rows)["ph"]["x"] is None
