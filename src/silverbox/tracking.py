"""Локальная история запусков. Сервер нужен только для просмотра в браузере."""
import json
from pathlib import Path
import subprocess

from mlflow import MlflowClient


def _revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_result(path: Path, result: dict, root: Path = Path(".mlflow"), *,
               checkpoint: Path | None = None) -> str:
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{root / 'runs.db'}")
    experiment = client.get_experiment_by_name("silverbox")
    if experiment is None:
        experiment_id = client.create_experiment(
            "silverbox", artifact_location=(root / "artifacts").as_uri()
        )
    else:
        experiment_id = experiment.experiment_id

    model, stage = result["model"], result["stage"]
    run = client.create_run(
        experiment_id, run_name=f"{model}-{stage}",
        tags={"model": model, "stage": stage, "mlflow.source.git.commit": _revision()},
    )
    run_id = run.info.run_id
    try:
        for key in ("mat_sha256", "train_samples", "initialization_samples"):
            client.log_param(run_id, key, result[key])
        if model == "duffing":
            for key in ("variant", "horizon", "input_offset_v", "scale_v", "train_windows"):
                client.log_param(run_id, key, result[key])
            for key, value in result["weights"].items():
                client.log_param(run_id, key, value)
            client.log_metric(run_id, "train_rmse_mv", result["train_rmse_mv"])
        if checkpoint is not None:
            for key, value in result["training"].items():
                client.log_param(run_id, key, value)
            for key, value in result["model_config"].items():
                client.log_param(run_id, f"model.{key}", json.dumps(value, sort_keys=True))
            for key in ("torch_version", "hardware", "best_epoch", "validation_samples"):
                client.log_param(run_id, key, result[key])
            for row in result["history"]:
                for key in ("train_mse_v2", "rmse_mv_validation"):
                    client.log_metric(run_id, f"epoch_{key}", row[key], step=row["epoch"])
            client.log_artifact(run_id, str(checkpoint))
        client.log_metric(run_id, "fit_seconds", result["fit_seconds"])
        for key, value in result["rmse_mv"].items():
            client.log_metric(run_id, f"rmse_mv_{key}", value)
        client.log_artifact(run_id, str(path))
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return run_id


def start_run(name, tags, root=Path(".mlflow")):
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{root / 'runs.db'}")
    experiment = client.get_experiment_by_name("silverbox")
    eid = experiment.experiment_id if experiment else client.create_experiment(
        "silverbox", artifact_location=(root / "artifacts").as_uri())
    run = client.create_run(eid, run_name=name, tags={**tags, "mlflow.source.git.commit": _revision()})
    return client, run.info.run_id
