"""Сверка итоговых прогнозов с MLflow и графики основного сравнения."""
import json
import numpy as np

from .archive_checks import logged
from .data import INIT, load, validation_split
from .figures import fragments, FREE, PH
from .final_eval import SCORES, OUT, summarize
from .plot_style import figure, save, science_style, PALETTE, OUT as FIGURES, legend_below, COLORS, OBS, INPUT

LABELS = {"arx":"ARX", "narx":"NARX", "duffing":"Дуффинг",
          "duffing_corrected":"Дуффинг + поправка", "night01_free":"Neural ODE",
          "night01_free_D":"Neural ODE + D", "night01_ph":"pH Neural ODE",
          "night01_ph_D":"pH Neural ODE + D"}


def verify(client, scores, records):
    assert len(scores["rows"]) == 24 and summarize(scores["rows"]) == scores["groups"]
    for row in scores["rows"]:
        run = client.get_run(row["run_id"])
        assert run.info.status == "FINISHED"
        filename = row["group"] + (f'_{row["seed"]}' if row["seed"] else "") + ".npz"
        with np.load(OUT/filename) as preds:
            np.testing.assert_array_equal(preds["arrow_full"][:32000], preds["arrow_no_extrapolation"])
            for key, rmse in row["rmse_mv"].items():
                signal, start = ("arrow_full", 32000) if key == "arrow_tail" else (key, INIT)
                y = records[signal].y
                np.testing.assert_array_equal(y[:INIT], preds[signal][:INIT])
                error = preds[signal][start:]-y[start:]
                if rmse is None:
                    assert not np.isfinite(error).all()
                    continue
                actual = 1000*np.linalg.norm(error)/np.sqrt(len(error))
                np.testing.assert_allclose([rmse, run.data.metrics["rmse_mv_"+key]], actual)


def plot(scores, tests):
    fig, axes = figure("RMSE на тесте, мВ   /   медиана и диапазон по трём seed", 1, 3,
                       layout="comparison", sharey=True, sharex=True)
    for ax, key, title in zip(axes, tests, ("Multisine", "Arrow", "Arrow без экстраполяции")):
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("RMSE, мВ")
        for i, group in enumerate(LABELS):
            s = scores["groups"][group][key]
            if s:
                color = PALETTE[i//2]
                ax.hlines(-i, s["low"], s["high"], lw=4, color=color)
                ax.scatter(s["median"], -i, s=110, color=color, zorder=3)
                ax.annotate(f'{s["median"]:.3f}', (s["high"], -i),
                            xytext=(9, -5), textcoords="offset points", fontsize=16)
        ax.margins(x=.32, y=.1)
    axes[0].set_yticks(-np.arange(len(LABELS)), labels=LABELS.values())
    save(fig, "16_final_scores")
    for key in ("multisine", "arrow_full"):
        r = tests[key]
        preds = {}
        for label, kind in ((FREE, "free"), (PH, "ph")):
            with np.load(OUT/f"night01_{kind}_D_42.npz") as file:
                preds[label] = 1000*file[key][INIT:]
        title = "Multisine" if key == "multisine" else "Arrow"
        y = 1000*r.y[INIT:]
        t = np.arange(len(y))/610.35
        fig, axes = figure(title+"   /   обе сети с D, seed 42", 4, layout="overview", sharex=True)
        axes[0].plot(t, 1000*r.u[INIT:], color=INPUT, lw=.5)
        axes[1].plot(t, y, color=OBS, lw=.5)
        for label, curve in preds.items():
            axes[2].plot(t, curve, color=COLORS[label], lw=.6)
            rms = np.sqrt(np.convolve((curve-y)**2, np.ones(90)/90, mode="valid"))
            axes[3].semilogy(t[89:], rms, color=COLORS[label], lw=1.5, label=label)
        limit = max(abs(y).max(), *(abs(v).max() for v in preds.values()))*1.05
        for ax in axes[1:3]:
            ax.set_ylim(-limit, limit)
        for ax, label in zip(axes, ("Вход V1", "Измерение V2", "Прогноз V2", "RMSE за 90 точек")):
            ax.set_ylabel(label+", мВ")
            ax.set_xlim(0, t[-1])
            if key == "arrow_full":
                ax.axvspan(t[32000-INIT], t[-1], color="#daa221", alpha=.18)
        axes[-1].set_xlabel("Время от первого прогноза, с")
        legend_below(fig, axes[3], 2)
        save(fig, "17_final_"+key+"_overview")
        fragments(1000*r.u[INIT:], 1000*r.y[INIT:], preds, 1/610.35, (FREE, PH),
                  "17_final_"+key, title+"   /   обе сети с D, seed 42")


if __name__ == "__main__":
    scores = json.loads(SCORES.read_text())
    train, tests = load()
    with logged("final-report", "test", scores["run_id"]) as (client, rid), science_style():
        verify(client, scores, dict(validation=validation_split(train)[1], **tests))
        plot(scores, tests)
        for file in FIGURES.glob("1[67]_final_*.png"):
            client.log_artifact(rid, str(file))
        client.log_artifact(rid, str(SCORES))
