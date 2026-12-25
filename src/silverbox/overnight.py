"""Ограниченная по времени парная серия Silverbox. Только подгонка и валидация."""
import argparse
from dataclasses import asdict, replace
import fcntl
import json
from pathlib import Path
import signal
import time

import numpy as np

from .data import MAT_SHA256, load
from .grid import plan
from .neural import Oscillator
from .search import Trial, run_trials


def paired_plan(seeds, epochs, horizon=36):
    defaults = {t.model: t for t in plan() if t.model_config["warmup"]
                and t.training.learning_rate == .001}
    for seed in seeds:
        for direct in (False, True):
            for kind in ("ph", "free"):
                base = defaults[kind]
                cfg = replace(base.training, seed=seed, epochs=epochs, horizon=horizon,
                              learning_rate=.0003 if kind == "ph" else .001,
                              physical_lr=.01 if kind == "ph" else None)
                yield Trial(kind, dict(base.model_config, feedthrough=direct), cfg)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def aggregate(trials, rows):
    groups = {}
    for trial, row in zip(trials, rows):
        key = trial.model + ("_with_D" if trial.model_config["feedthrough"] else "_zero")
        group = groups.setdefault(key, {"values": {}, "failed_seeds": []})
        if row["status"] == "ok":
            group["values"][str(trial.training.seed)] = row["rmse_mv_validation"]
        else:
            group["failed_seeds"].append(trial.training.seed)
    for group in groups.values():
        values = list(group["values"].values())
        if values:
            group["median_mv"] = float(np.median(values))
            group["quartiles_mv"] = np.percentile(values, [25, 75]).tolist()
    return groups


def execute(root, trials, minutes):
    from .tracking import start_run
    manifest = root/"plan.json"
    planned = [asdict(t) for t in trials]
    if manifest.exists() and json.loads(manifest.read_text()) != planned:
        raise ValueError("План серии изменился")
    if not manifest.exists():
        write_json(manifest, planned)
    state_path = root / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {"started": time.time(), "deadline": time.time()+60*minutes}
    def update(status):
        state["status"] = status
        write_json(state_path, state)
        print(time.strftime("%H:%M:%S"), status, flush=True)

    def before(index, trial):
        if (root/"STOP").exists():
            return False
        # Оставляем время на полную валидацию и сводку.
        reserve = trial.training.epochs * (230 if trial.model == "ph" else 90)
        reserve *= (trial.training.history + trial.training.horizon) / (trial.training.history + 36)
        if time.time()+reserve > state["deadline"]:
            return False
        # Блокировка night.lock исключает второй экземпляр этой серии.
        incomplete = root / f"trial-{index:04d}"
        if incomplete.exists():
            run_file = incomplete / "run_id.txt"
            if run_file.exists():
                from mlflow import MlflowClient
                previous = run_file.read_text().strip()
                tracker = MlflowClient(tracking_uri=f"sqlite:///{Path('.mlflow/runs.db').resolve()}")
                old = tracker.get_run(previous)
                if old.data.tags.get("series") != root.name or old.data.tags.get("trial") != incomplete.name:
                    raise ValueError("Чужой каталог запуска")
                if old.info.status == "RUNNING":
                    tracker.set_terminated(previous, status="KILLED")
            incomplete.rename(root / f"interrupted-{index:04d}-{time.time_ns()}")
        update(f"RUNNING {index+1}/{len(trials)}")
        return True

    def stop(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    seconds = int(state["deadline"]-time.time())
    if seconds <= 0:
        return
    signal.alarm(seconds)
    update("STARTING")
    try:
        rows = run_trials(trials, lambda name, cfg: Oscillator(**cfg), load()[0], root,
                          data_sha256=MAT_SHA256, track=True, resume=True, before_trial=before)
        groups = aggregate(trials, rows)
        write_json(root/"aggregate.json", groups)
        partial = "STOPPED" if (root/"STOP").exists() else "TIME_LIMIT"
        update("FINISHED" if len(rows) == len(trials) else partial)
        client, rid = start_run(root.name+"-summary", {"stage":"validation", "model":"summary",
                                                       "source":root.name})
        try:
            for key, group in groups.items():
                if group["values"]:
                    client.log_metric(rid, key+"_median_mv", group["median_mv"])
            for name in ("plan.json", "state.json", "summary.jsonl", "aggregate.json"):
                if (root/name).exists():
                    client.log_artifact(rid, str(root/name))
            client.set_terminated(rid)
        except Exception:
            client.set_terminated(rid, status="FAILED")
            raise
    except BaseException:
        update("INTERRUPTED")
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--horizon", type=int, default=36)
    parser.add_argument("--minutes", type=int, default=350)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    with (args.directory/"night.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.directory, list(paired_plan(args.seeds, args.epochs, args.horizon)), args.minutes)
