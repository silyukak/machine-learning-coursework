"""Как менялись loss на обучающих окнах и RMSE непрерывного прогноза."""
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from .plot_style import PALETTE, OUT, figure, legend_below, save, science_style

SOURCE = Path("results/physical_validation.json")


def plot(rows):
    fig, axes = figure("pH Neural ODE   /   обучение по окнам и проверка на всей траектории",
                       2, 2, layout="square_panels")
    for color, row in zip(PALETTE, rows, strict=True):
        cfg = row["training"]
        label = f'{cfg["learning_rate"]} / {cfg["physical_lr"]}'
        step = [s["step"] for s in row["steps"] if s["step"]]
        rms = np.array([s["window_rmse_mv"] for s in row["steps"] if s["step"]])
        epochs = [h["epoch"] for h in row["history"]]
        mse = [h["train_mse_v2"]*1e6 for h in row["history"]]
        val = [h["rmse_mv_validation"] for h in row["history"]]
        np.testing.assert_allclose((rms.reshape(len(epochs), -1)**2).mean(axis=1), mse)
        style = dict(color=color, label=label, lw=2.5)
        axes[0, 0].plot(step, rms**2, ".-", **style)
        axes[0, 1].plot(step, rms, ".-", **style)
        axes[1, 0].plot(epochs, mse, "o-", **style)
        axes[1, 1].plot(epochs, val, "o-", **style)
    for ax, title, metric, ticks in zip(axes.flat,
        ("Потери за 10 обновлений", "Ошибка за 10 обновлений",
         "Потери за эпоху", "Валидация · 12 963 точки"),
        ("MSE, мВ²", "RMSE, мВ", "MSE, мВ²", "RMSE, мВ"),
        ([5, 10, 30, 100, 300, 1000, 2000], [2, 3, 5, 10, 20, 30, 50],
         [15, 30, 60, 100, 200, 400, 600], [2, 3, 4, 6, 8, 10, 14]), strict=True):
        ax.set(title=title, ylabel=metric, yscale="log")
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    for ax in axes[0]:
        ax.axvline(100, color="black", ls=":", lw=1.5)
        ax.set_xlabel("Обновления Adam")
    for ax in axes[1]:
        ax.set_xticks([1, 2], ["Эпоха 1", "Эпоха 2"])
        ax.set_xlim(.91, 2.09)
    legend_below(fig, axes[0, 0], 4)
    fig.legends[0].set_title("Шаг Adam сети / шаг для b и γ", prop={"size": 16})
    save(fig, "13_loss")


if __name__ == "__main__":
    with science_style():
        plot(json.loads(SOURCE.read_text())["rows"])
    from .archive_checks import logged
    with logged("physical02-curves", "validation", "physical02") as (client, rid):
        client.log_artifact(rid, str(SOURCE))
        client.log_artifact(rid, str(OUT/"13_loss.png"))
