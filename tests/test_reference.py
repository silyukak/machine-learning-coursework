import numpy as np
import pytest

from silverbox.data import CACHE, Record, load
from silverbox.reference import fit_reference, reference_file, select, verify


@pytest.mark.parametrize("degree", [1, 3])
def test_warmup_ignores_later_measurements(degree):
    rng = np.random.default_rng(42)
    model = fit_reference(Record(rng.normal(size=500), rng.normal(size=500)), 14, 7, degree)
    u, history = rng.normal(size=100), rng.normal(size=50)
    assert model.start == 13
    forecast = model.predict(u, history)
    history[13:] = np.nan
    np.testing.assert_array_equal(model.predict(u, history), forecast)
    assert np.isfinite(forecast).all()


def test_corrupt_reference_is_rejected(tmp_path):
    (tmp_path / "ARX_SB.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        reference_file("ARX", tmp_path)


def test_published_predictions():
    files = ("Silverbox/SilverboxFiles/SNLS80mV.mat", "ARX_SB.npz", "PNARX_SB.npz")
    if not all((CACHE / file).is_file() for file in files):
        pytest.skip("Сначала запустите python -m silverbox.reference")
    train, tests = load()
    arx, pnarx = select(train)
    assert (arx.nx, arx.ny, len(pnarx.weights)) == (14, 7, 7)
    for name, model in (("ARX", arx), ("PNARX", pnarx)):
        verify(name, model, tests)
