from dataclasses import replace
import json
from pathlib import Path
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from silverbox.data import Record, validation_split
from silverbox.evaluation import evaluate
from silverbox.training import TrainConfig, load_best, seed_everything, train_windows, windows

CONFIG = TrainConfig(seed=13, history=3, horizon=5, batch_size=8, epochs=3,
                     batches_per_epoch=2, learning_rate=.01, dtype="float64")


class Gain(torch.nn.Module):
    """Тестовый скалярный коэффициент, без предположений о динамике Silverbox."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(()) * .1)

    def forward(self, inputs, past):
        assert past.shape[1] == (3 if self.training else 50)
        assert past.untyped_storage().nbytes() == past.numel() * past.element_size()
        return self.weight * inputs[:, past.size(1):]


def signal():
    u = np.linspace(.001, .01, 500)
    y = u.copy()
    # На валидации оптимальное значение противоположно обучающему.
    y[400:] *= -1
    return Record(u, y)


def run(directory, config=CONFIG, track=False):
    return train_windows(Gain, signal(), config, directory, model_name="gain",
                         model_config={"scale": 1}, data_sha256="fixture", track=track)


def test_seed():
    def draw():
        seed_everything(18)
        return random.random(), np.random.rand(), torch.rand(()).item()
    assert draw() == draw()


def test_windows_include_last_sample_and_isolate_targets():
    x = torch.arange(10.)
    u, past, target = windows(x, x+10, torch.tensor([0, 5]), 2, 3)
    assert u.tolist() == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    assert past.tolist() == [[10, 11], [15, 16]]
    assert target.tolist() == [[12, 13, 14], [17, 18, 19]]
    assert past.untyped_storage().nbytes() == past.numel() * past.element_size()
    with pytest.raises(IndexError):
        windows(x, x+10, torch.tensor([6]), 2, 3)


def test_repeat_and_reload_best(tmp_path):
    result = run(tmp_path / "a")
    assert result["history"] == run(tmp_path / "b")["history"]
    assert result["best_epoch"] == 1
    assert result["history"][0]["train_mse_v2"] > result["history"][-1]["train_mse_v2"]
    assert json.loads((tmp_path / "a/result.json").read_text()) == result
    model = load_best(Gain().double(), tmp_path / "a")
    assert not model.training
    _, val = validation_split(signal())

    def predict(u, past):
        with torch.no_grad():
            future = model(torch.tensor(u)[None], torch.tensor(past)[None])[0].numpy()
        return np.concatenate([past, future])

    assert evaluate(predict, val) == pytest.approx(result["rmse_mv"]["validation"])
    with pytest.raises(FileExistsError):
        run(tmp_path / "a")


def test_invalid_config_and_nonfinite_output(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path / "bad", replace(CONFIG, history=51))
    with pytest.raises(ValueError):
        replace(CONFIG, learning_rate=float("nan"))
    record = signal()
    record.y[:] = np.nan
    with pytest.raises(FloatingPointError):
        train_windows(Gain, record, CONFIG, tmp_path / "nan", model_name="gain",
                      model_config={}, data_sha256="fixture")
    assert not (tmp_path / "nan/best.pt").exists()


def test_neural_tracking(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    result = run(tmp_path / "a", track=True)
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/.mlflow/runs.db")
    exp = client.get_experiment_by_name("silverbox")
    tracked, = client.search_runs([exp.experiment_id])
    assert tracked.data.params["seed"] == "13"
    assert tracked.data.params["model.scale"] == "1"
    assert tracked.data.metrics["rmse_mv_validation"] == result["rmse_mv"]["validation"]
    assert len(client.get_metric_history(tracked.info.run_id, "epoch_train_mse_v2")) == 3
    saved = client.download_artifacts(tracked.info.run_id, "best.pt")
    assert Path(saved).read_bytes() == (tmp_path / "a/best.pt").read_bytes()


def test_trial_plan_records_divergence_and_continues(tmp_path):
    from silverbox.search import Trial, run_trials

    def factory(name, settings):
        model = Gain()
        if settings["diverge"]:
            with torch.no_grad():
                model.weight.fill_(float("inf"))
        return model

    plan = [Trial("gain", {"diverge": flag}, CONFIG) for flag in (True, False)]
    out = tmp_path / "trials"
    summary = run_trials(plan, factory, signal(), out, data_sha256="fixture")
    assert [row["status"] for row in summary] == ["diverged", "ok"]
    assert (out / "trial-0001/best.pt").exists()
    assert len(json.loads((out / "plan.json").read_text())) == 2
    assert [json.loads(line) for line in (out / "summary.jsonl").read_text().splitlines()] == summary


def test_train_through_force_and_rollout(tmp_path):
    from silverbox.integration import potential_force, rollout

    class TestOscillator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.tensor(.5))

        def forward(self, inputs, past):
            def rhs(x, u):
                q, p = x.unbind(-1)
                force = potential_force(lambda z: self.a*z.square()/2, q)
                return torch.stack((p, force), -1)

            x0 = torch.stack((past[:, -1], torch.zeros_like(past[:, -1])), -1)
            u = inputs[:, past.size(1)-1:]
            return rollout(rhs, x0, u, .1, interpolation="hold")[:, 1:, 0]

    config = replace(CONFIG, epochs=1, batches_per_epoch=1)
    directory = tmp_path / "oscillator"
    train_windows(TestOscillator, signal(), config, directory, model_name="test_oscillator",
                  model_config={"dt": .1}, data_sha256="fixture")
    loaded = load_best(TestOscillator().double(), directory)
    assert loaded.a.item() != .5


def test_cuda_training_when_requested(tmp_path):
    import os
    if os.environ.get("SILVERBOX_TEST_CUDA") != "1":
        pytest.skip("Для проверки на GPU задайте SILVERBOX_TEST_CUDA=1")
    config = replace(CONFIG, device="cuda", dtype="float32")
    first = run(tmp_path / "cuda-a", config)
    assert first["history"] == run(tmp_path / "cuda-b", config)["history"]
    loaded = load_best(Gain(), tmp_path / "cuda-a")
    assert loaded.weight.isfinite()


def test_failure_tracked(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    record = signal()
    record.y[:] = np.nan
    with pytest.raises(FloatingPointError):
        train_windows(Gain, record, CONFIG, tmp_path / "nan", model_name="gain",
                      model_config={}, data_sha256="fixture", track=True)
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/.mlflow/runs.db")
    run = client.get_run((tmp_path / "nan/run_id.txt").read_text())
    assert run.info.status == "FAILED"
    assert run.data.tags["error"]


def test_neural_snapshots_and_validation_predictions(tmp_path):
    cfg = replace(CONFIG, batches_per_epoch=11, epochs=2)
    result = run(tmp_path / "epochs", config=cfg)
    folder = tmp_path / "epochs"
    _, val = validation_split(signal())
    steps = [json.loads(line)["step"] for line in (folder / "steps.jsonl").read_text().splitlines()]
    assert steps == [0, 10, 11, 21, 22]
    for i, step in enumerate((11, 22)):
        assert (folder / f"step-{step:05}.pt").is_file()
        pred = np.load(folder / f"validation-{step:05}.npy")
        score = 1000*np.sqrt(np.mean((pred-val.y[50:])**2))
        assert score == pytest.approx(result["history"][i]["rmse_mv_validation"])


def test_resume_preserves_completed_trials(tmp_path):
    from silverbox.search import Trial, run_trials
    plan = [Trial("gain", {}, CONFIG), Trial("gain", {}, replace(CONFIG, seed=3))]
    folder = tmp_path / "series"
    def build(name, settings):
        return Gain()
    original = run_trials(plan, build, signal(), folder, data_sha256="fixture")
    # Имитация остановки после первого опыта в отдельной временной папке.
    (folder/"trial-0001").rename(folder/"archived")
    (folder/"summary.jsonl").write_text(json.dumps(original[0])+"\n")
    with pytest.raises(ValueError, match="План"):
        run_trials(plan[::-1], build, signal(), folder, data_sha256="fixture", resume=True)
    again = run_trials(plan, build, signal(), folder, data_sha256="fixture", resume=True)
    assert again[0] == original[0]
    assert again[1]["rmse_mv_validation"] == original[1]["rmse_mv_validation"]
