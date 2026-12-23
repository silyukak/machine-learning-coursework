"""Локальная история запусков. Сервер нужен только для просмотра в браузере."""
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


def log_result(path: Path, result: dict, root: Path = Path(".mlflow")) -> str:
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
        client.log_metric(run_id, "fit_seconds", result["fit_seconds"])
        for key, value in result["rmse_mv"].items():
            client.log_metric(run_id, f"rmse_mv_{key}", value)
        client.log_artifact(run_id, str(path))
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return run_id
