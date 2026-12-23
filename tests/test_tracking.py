import json
from pathlib import Path

import pytest


def test_local_tracking_round_trip(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from silverbox.tracking import log_result

    root = tmp_path / "store"
    path = tmp_path / "result.json"
    result = {
        "stage": "validation", "model": "narx", "weights": {"bias": .01},
        "train_samples": 1000, "initialization_samples": 50, "mat_sha256": "fixture",
        "fit_seconds": .01, "rmse_mv": {"validation": 2.5},
    }
    path.write_text(json.dumps(result))
    first = log_result(path, result, root)
    second = log_result(path, result, root)
    assert first != second
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{root / 'runs.db'}")
    run = client.get_run(first)
    assert run.info.status == "FINISHED"
    assert run.data.tags["stage"] == "validation"
    assert run.data.params["train_samples"] == "1000"
    assert run.data.metrics["rmse_mv_validation"] == 2.5
    saved = client.download_artifacts(first, "result.json")
    assert json.loads(Path(saved).read_text()) == result
