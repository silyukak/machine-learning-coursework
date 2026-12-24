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


def test_physical_groups():
    from silverbox.physical_grid import physical_plan
    from silverbox.neural import Oscillator
    from silverbox.training import make_optimizer

    trials = list(physical_plan())
    assert len(trials) == 4
    assert {(t.training.learning_rate, t.training.physical_lr) for t in trials} == set(
        product((.001, .0003), (.005, .01)))
    model = Oscillator(**trials[0].model_config)
    net, physical = make_optimizer(model, trials[0].training).param_groups
    assert set(net["params"]) == set(model.net.parameters())
    assert set(physical["params"]) == {model.b, model.gamma}
    assert [net["lr"], physical["lr"]] == [.001, .005]
