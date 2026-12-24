from itertools import product

import pytest

pytest.importorskip("torch")

from silverbox.grid import plan


def test_paired_grid():
    trials = list(plan())
    assert len(trials) == 8
    assert {(t.model, t.model_config["warmup"], t.training.learning_rate)
            for t in trials} == set(product(("free", "ph"), (False, True), (.001, .003)))
    for a, b in zip(trials[::2], trials[1::2], strict=True):
        assert a.training == b.training
        assert a.training.device == "cuda"
        assert a.training.history == 50
        assert not a.model_config["feedthrough"]
        assert a.model_config | {"kind": "ph"} == b.model_config
