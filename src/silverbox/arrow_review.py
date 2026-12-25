"""Диагностика основной серии на Arrow по сохранённым прогнозам."""
import csv
import json
from pathlib import Path

import numpy as np

from .archive_checks import logged
from .data import INIT, load, validation_split
from .extrapolation import forces, SEEDS
from .final_eval import MANIFEST, OUT, SCORES
from .final_report import LABELS
from .plot_style import figure, save, science_style, INPUT, OBS, PALETTE, OUT as FIG

CUT = 32000 - INIT
WINDOW = 90


def read_predictions(scores, y):
    predictions, rows = {}, []
    for group in LABELS:
        values = []
        for seed in SEEDS if group.startswith("night01") else [None]:
            name = group + (f"_{seed}" if seed else "")
            with np.load(OUT / (name + ".npz")) as f:
                pred = 1000 * f["arrow_full"][INIT:]
            values.append(pred)
            ref = next(r["rmse_mv"] for r in scores["rows"]
                       if r["group"] == group and r["seed"] == seed)
            err = pred - y
            row = dict(model=group, seed=seed, multisine=ref["multisine"])
            for key, part in zip(("arrow_no_extrapolation", "arrow_tail", "arrow_full"),
                                 (err[:CUT], err[CUT:], err)):
                row[key] = np.sqrt(np.mean(part**2))
                np.testing.assert_allclose(row[key], ref[key])
            row.update(tail_sse_pct=100*np.sum(err[CUT:]**2)/np.sum(err**2),
                       peak_abs_error_mv=np.max(abs(err)),
                       max_rmse90_mv=rolling(err).max())
            rows.append(row)
        predictions[group] = np.array(values)
    with open("results/arrow_review.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return predictions


def rolling(error):
    return np.sqrt(np.convolve(error**2, np.ones(WINDOW)/WINDOW, mode="valid"))


def draw(u, y, predictions, zoom):
    peak = np.argmax(abs(y))
    part = slice(peak-30, peak+70) if zoom else slice(None)
    t = np.arange(len(y)) - peak if zoom else np.arange(len(y))/610.35
    title = ("Arrow   /   измерение V2 и прогнозы у максимума |V2|, мВ" if zoom else
             "Arrow   /   RMSE за последние 90 отсчётов, мВ   •   шкала одинакова внутри строки")
    fig, axes = figure(title, 5, 2, sharex=True, sharey="row")
    fig.set_size_inches(20, 17)
    for ax, v, label, color in zip(axes[0], (u, y), ("Вход V1", "Измерение V2"), (INPUT, OBS)):
        ax.plot(t[part], v[part], color=color, lw=2 if zoom else .5)
        ax.set_title(label + ", мВ")
    for ax, (group, preds) in zip(axes[1:].flat, predictions.items(), strict=True):
        ax.set_title(LABELS[group])
        if zoom:
            ax.plot(t[part], y[part], color=OBS, lw=4, label="Измерение V2")
        for seed, color, pred in zip(SEEDS, PALETTE[1:], preds):
            label = f"seed {seed}" if len(preds) > 1 else "Прогноз"
            if zoom:
                ax.plot(t[part], pred[part], "--", color=color, label=label)
            else:
                ax.plot(t[WINDOW-1:], rolling(pred-y), color=color, lw=1.5, label=label)
    if not zoom:
        for ax in axes[1:, 0]:
            ax.set_ylim(bottom=0)
    for ax in axes.flat:
        if not zoom:
            ax.axvspan(t[CUT], t[-1], color="#edb24d", alpha=.17)
        ax.set_xlim(t[part][0], t[part][-1])
    for ax in axes[-1]:
        ax.set_xlabel("Отсчёты относительно пика" if zoom else "Время от первого прогноза, с")
    handles = {}
    for ax in axes[1:, 0]:
        lines, labels = ax.get_legend_handles_labels()
        handles.update(zip(labels, lines))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=len(handles))
    save(fig, "24_arrow_peak_all" if zoom else "23_arrow_linear")


def potential(fit):
    manifest = json.loads(MANIFEST.read_text())
    x = np.linspace(-3.1, 3.1, 621)
    fig, axes = figure("Потенциал и нелинейная часть силы   /   охрой выделена область за диапазоном V2 подгонки",
                       2, 2, sharex=True, sharey="row")
    fig.set_size_inches(19, 11)
    for col, direct in enumerate((False, True)):
        curves, _ = forces(manifest, x, feedthrough=direct)
        axes[0, col].set_title("pH Neural ODE" + (" + D" if direct else " без D"))
        for (name, (energy, force)), color in zip(curves.items(), [OBS, *PALETTE[1:]], strict=True):
            for ax, v in zip(axes[:, col], (energy, force+manifest["duffing"]["a"]*x)):
                ax.plot(x, v, color=color, ls="--" if name == "Дуффинг" else "-", label=name)
        for ax in axes[:, col]:
            ax.axvspan(x[0], (fit.y.min()-.0008)/.1, color="#edb24d", alpha=.2)
            ax.axvspan((fit.y.max()-.0008)/.1, x[-1], color="#edb24d", alpha=.2)
            ax.set_xlim(x[0], x[-1])
        axes[1, col].set_xlabel("Нормированная координата Q")
    axes[0, 0].set_ylabel("U(Q) − U(0)")
    axes[1, 0].set_ylabel("F(Q) + aQ")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(fig, "25_arrow_potentials")


if __name__ == "__main__":
    scores = json.loads(SCORES.read_text())
    train, tests = load()
    arrow = tests["arrow_full"]
    with logged("arrow-review", "diagnostic", scores["run_id"]) as (client, rid), science_style():
        y = 1000 * arrow.y[INIT:]
        predictions = read_predictions(scores, y)
        for zoom in (False, True):
            draw(1000 * arrow.u[INIT:], y, predictions, zoom)
        potential(validation_split(train)[0])
        for path in [Path(__file__), Path("results/arrow_review.csv"), FIG/"23_arrow_linear.png",
                     FIG/"24_arrow_peak_all.png", FIG/"25_arrow_potentials.png"]:
            client.log_artifact(rid, str(path))
