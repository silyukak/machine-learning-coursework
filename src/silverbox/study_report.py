"""Графики завершённой серии physical02. Официальные RMSE читаются из MLflow."""
import json
from pathlib import Path

import numpy as np
import torch

from . import figures as fig, defense, plot_style
from .archive_checks import logged
from .correction import errors
from .data import load, validation_split, INIT, MAT_SHA256
from .duffing import Duffing, SCALE
from .grid_report import report
from .initialization import centered_input
from .integration import potential_force
from .models import fit
from .neural import Oscillator
from .training import load_best

FOLDER = Path("results/neural/physical02")
FIRST = Path("results/neural/grid01")
RESULTS = Path("results/physical_validation.json")


def read(path):
    return json.loads(path.read_text())


def series(rows, client):
    for row in rows:
        directory = FOLDER / row["trial"]
        row["run_id"] = (directory/"run_id.txt").read_text()
        tracked = client.get_run(row["run_id"])
        if tracked.info.status != "FINISHED":
            raise ValueError(f'Проверить запуск {row["run_id"]}')
        row["history"] = read(directory/"result.json")["history"]
        row["steps"] = [json.loads(s) for s in (directory/"steps.jsonl").read_text().splitlines()]
        for key in ("b", "c", "D", "window_rmse_mv", "gradient_norm"):
            saved = sorted(client.get_metric_history(row["run_id"], key), key=lambda h:h.step)
            assert [v.step for v in saved] == [h["step"] for h in row["steps"] if key in h]
            np.testing.assert_allclose([v.value for v in saved], [h[key] for h in row["steps"] if key in h])
        np.testing.assert_allclose(tracked.data.metrics["rmse_mv_validation"], row["rmse_mv_validation"])


def test_scores(client, eid):
    out = {}
    for key, name in [("arx", "ARX"), ("narx", "NARX"), ("reference-arx", "ARX · статья"),
                      ("reference-pnarx", "PNARX · статья")]:
        runs = client.search_runs([eid], filter_string=f"tags.model = '{key}' AND tags.stage = 'test' AND attributes.status = 'FINISHED'")
        run = next(r for r in runs if r.data.params["mat_sha256"] == MAT_SHA256)
        out[name] = {k.removeprefix("rmse_mv_"): v for k,v in run.data.metrics.items() if k.startswith("rmse_mv_")}
    return out


@torch.no_grad()
def forces(rows, best, weights, q_fit):
    q = torch.linspace(float(q_fit.min()), float(q_fit.max()), 501)
    x = q.numpy()
    reference = -weights["a"]*x - weights["beta"]*x**3
    for row in rows:
        directory = FOLDER / row["trial"]
        model = Oscillator(**row["model_config"])
        snapshots = {}
        for file in sorted(directory.glob("step-*.pt")):
            step = int(file.stem.split("-")[1])
            model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            force = potential_force(model.potential, q).numpy()
            energy = (model.potential(q)-model.potential(q.new_zeros(1))).numpy()
            selected = step == row["best_epoch"]*row["training"]["batches_per_epoch"]
            snapshots[step] = dict(force=force, energy=energy, best=selected)
        row["force_steps"] = list(snapshots)
        row["force_rms"] = [fig.rms(s["force"]-reference) for s in snapshots.values()]
        if row["trial"] == best["trial"]:
            fig.potential(q_fit, x, snapshots, weights)
            selected_curves = snapshots
    return x, selected_curves


@torch.no_grad()
def free_prediction(val):
    first = read(Path("results/grid_validation.json"))
    path = FIRST / first["best"]["free"]
    run = read(path/"result.json")
    model = load_best(Oscillator(**run["model_config"]), path)
    y = model(torch.Tensor(val.u)[None], torch.Tensor(val.y[:INIT])[None])[0].numpy()
    np.testing.assert_allclose(fig.rms(1000*(y-val.y[INIT:])), run["rmse_mv"]["validation"], atol=.001)
    return y


def main():
    rows, winners = report(FOLDER)
    best = winners["ph"]
    with logged("physical02-report", "validation", "physical02") as (client, rid):
        eid = client.get_run(rid).info.experiment_id
        series(rows, client)
        official = test_scores(client, eid)
        train, tests = load()
        subset, val = validation_split(train)
        weights = read(Path("results/duffing_validation.json"))["runs"]["l4_d3_h288"]["weights"]
        transfer = read(Path("results/correction_transfer.json"))
        first = read(Path("results/grid_validation.json"))
        y, u = 1000*val.y[INIT:], 1000*val.u[INIT:]
        x = 1000*centered_input(val.u[INIT:])
        step = best["training"]["batches_per_epoch"]*best["best_epoch"]
        y_ph = np.load(FOLDER/best["trial"]/f"validation-{step:05}.npy")
        preds = {fig.PH: 1000*y_ph.astype(float), fig.FREE: 1000*free_prediction(val).astype(float)}
        for name in ("ARX", "NARX"):
            m = fit(subset, cubic=name == "NARX")
            preds[name] = 1000*m.predict(val.u, val.y[:INIT])[INIT:]
        preds[fig.DUFF] = y + errors(Duffing(**weights), val.u, val.y)
        preds[fig.FIX] = preds[fig.DUFF] - np.polyval(transfer["coef"], x)
        scores = {k: fig.rms(v-y) for k,v in preds.items()}
        np.testing.assert_allclose(scores[fig.PH], best["rmse_mv_validation"], atol=1e-5)
        np.testing.assert_allclose(scores[fig.FIX], transfer["validation"]["corrected_mv"])
        fig.coverage(subset, val, tests)
        arrow = tests["arrow_full"]
        previous = {}
        for name in ("ARX", "NARX"):
            m = fit(train, cubic=name == "NARX")
            previous[name] = 1000*m.predict(arrow.u, arrow.y[:INIT])[INIT:]
            np.testing.assert_allclose(fig.rms(previous[name]-1000*arrow.y[INIT:]),
                                       official[name]["arrow_full"])
        fig.arrow(1000*arrow.u[INIT:], 1000*arrow.y[INIT:], previous, arrow.sampling_time)
        fig.transfer_plot(x, preds[fig.DUFF]-y, preds[fig.FIX]-y, transfer)
        fig.overview(u, y, preds, val.sampling_time)
        for group, file, title in [
            ((fig.FREE, fig.PH), "03_neural", "Нейросети"),
            (("ARX", "NARX"), "04_baseline", "Авторегрессии"),
            ((fig.DUFF, fig.FIX), "05_duffing", "Дуффинг с прогревом"),
        ]:
            fig.fragments(u, y, preds, val.sampling_time, group, file, title+"   /   валидация")
        fig.residuals(x, y, preds, val.sampling_time)
        q, curves = forces(rows, best, weights, (subset.y-weights["output_offset"])/SCALE)
        fig.training(rows, weights)
        fig.quality(scores, official, transfer)
        fig.search_plot(first["rows"], rows)
        defense.render(subset, val, tests, u, y, preds, scores, transfer, q, curves, weights)
        summary = dict(mat_sha256=MAT_SHA256, best=best["trial"], scores_mv=scores, official_mv=official,
                       windows={k:[s.start+1,s.stop] for k,s in fig.intervals(y)}, rows=rows)
        RESULTS.write_text(json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
        client.log_param(rid, "best_ph", best["trial"])
        client.log_param(rid, "best_free", first["best"]["free"])
        for row in rows:
            client.log_param(rid, row["trial"], row["run_id"])
        keys = {fig.PH: "ph", fig.FREE: "free", "ARX": "arx", "NARX": "narx",
                fig.DUFF: "duffing", fig.FIX: "corrected"}
        for label, value in scores.items():
            client.log_metric(rid, keys[label]+"_rmse_mv_validation", value)
        client.log_artifacts(rid, str(plot_style.OUT), artifact_path="figures")
        for path in [RESULTS, "results/grid_validation.json", "results/correction_transfer.json", FOLDER/"plan.json",
                     FOLDER/"summary.jsonl", "docs/plots.md"]:
            client.log_artifact(rid, str(path))
        replay = FOLDER / "predictions_mv.npz"
        np.savez_compressed(replay, **preds)
        client.log_artifact(rid, str(replay))
        print(scores, summary["windows"])


if __name__ == "__main__":
    with plot_style.science_style():
        main()
