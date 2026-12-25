from dataclasses import replace
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from silverbox import overnight
from silverbox.data import Record

render = runpy.run_path(str(Path(__file__).parents[1]/"scripts/night_status.py"))["render"]


def test_paired_plan_and_aggregate():
    trials = list(overnight.paired_plan([42, 43, 44], 10))
    assert len(trials) == 12
    for i, t in enumerate(trials):
        assert t.training.seed == 42 + i//4
        assert t.training.epochs == 10 and t.training.batches_per_epoch == 100
        assert t.model_config["feedthrough"] == (i%4 >= 2)
        assert t.model_config["warmup"]
        assert t.training.physical_lr == (.01 if t.model == "ph" else None)
    rows = [{"status": "ok", "rmse_mv_validation": i} for i in range(12)]
    rows[2] = {"status": "diverged"}
    result = overnight.aggregate(trials, rows)
    assert result["ph_with_D"]["failed_seeds"] == [42]
    assert result["ph_with_D"]["median_mv"] == 8
    assert result["free_zero"]["median_mv"] == 5


def test_short_series_and_monitor(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    root = tmp_path/"smoke"
    root.mkdir()
    x = np.sin(np.arange(300))*.01
    monkeypatch.setattr(overnight, "load", lambda: (Record(x, x), {}))
    trials = list(overnight.paired_plan([42], 1))[-1:]
    trial = trials[0]
    cfg = replace(trial.training, device="cpu", batch_size=2, batches_per_epoch=1, horizon=3)
    trials = [replace(trial, training=cfg)]
    overnight.execute(root, trials, 10)
    assert "1/1" in render(root)
    assert "FINISHED" in render(root)
    assert json.loads((root/"aggregate.json").read_text())["free_with_D"]["values"]["42"] > 0
    assert "D" in json.loads((root/"trial-0000/steps.jsonl").read_text().splitlines()[-1])


def test_stop_before_next_trial(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    root = tmp_path/"extra"
    root.mkdir()
    (root/"STOP").touch()
    monkeypatch.setattr(overnight, "load", lambda: (None, {}))
    overnight.execute(root, list(overnight.paired_plan([45], 1)), 10)
    assert "STOPPED" in render(root)
    assert "Опыт 1" not in render(root)
    assert not (root/"trial-0000").exists()


def test_long_horizon_only_changes_window_and_epochs():
    original = list(overnight.paired_plan([42, 43], 10))
    longer = list(overnight.paired_plan([42, 43], 8, 72))
    assert len(longer) == 8
    for a, b in zip(original, longer, strict=True):
        assert a.training.horizon == 36
        assert replace(a, training=replace(a.training, epochs=8, horizon=72)) == b
