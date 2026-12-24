"""Пять векторных страниц для доклада с крупными подписями."""
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .figures import coverage, intervals, time_labels, time_panel
from . import plot_style
from .plot_style import COLORS, DUFF, FIX, FREE, OBS, PH, figure, legend_below, save


def render(fit, val, tests, u, y, preds, scores, transfer, q, curves, weights):
    with PdfPages(plot_style.OUT/"defense.pdf", metadata={"Title": "Silverbox · графики к защите"}) as pdf:
        coverage(fit, val, tests, pdf=pdf)

        fig, axes = figure("Поправка по текущему входу V1   /   проверка переноса", 1, 2)
        for key, name in (("rmse_mv", DUFF), ("corrected_mv", FIX)):
            axes[0].plot(np.arange(4), [r[key] for r in transfer["abs_input_bins"]],
                         "o-", lw=3, color=COLORS[name], label=name)
            offset = -.18 if name == DUFF else .18
            bars = axes[1].bar(np.arange(2)+offset,
                               [transfer[k][key] for k in ("validation","schroeder")],
                               width=.34, color=COLORS[name])
            axes[1].bar_label(bars, fmt="%.3f", padding=6)
        axes[0].set_xticks(range(4), ["0–10", "10–20", "20–40", "≥40"])
        axes[0].set(xlabel="Модуль центрированного V1, мВ", ylabel="RMSE, мВ",
                    title="Валидация по амплитуде", ylim=(0, 2.1))
        axes[1].set_xticks([0,1], ["Валидация", "Шрёдер"])
        axes[1].set(title="Те же коэффициенты на другой записи", ylabel="RMSE, мВ", ylim=(0,1.35))
        legend_below(fig, axes[0], 2)
        save(fig, None, pdf=pdf)

        fig, axes = figure("Один вход, два прогноза   /   валидация", 3, 2, sharex="col",
                           height_ratios=[.9,1.25,1])
        for j, (label, part) in enumerate(intervals(y)[1:]):
            axes[0, j].set_title(label)
            time_panel(axes[:, j], u, y, preds, val.sampling_time, (FREE, PH), part)
        time_labels(axes[:, 0])
        legend_below(fig, axes[1, 0], 3)
        save(fig, None, pdf=pdf)

        fig, axes = figure("Как изменилась форма потенциала и силы", 1, 2, sharex=True)
        a, beta = weights["a"], weights["beta"]
        axes[0].plot(q, a*q**2/2 + beta*q**4/4, color=OBS, lw=3, label=DUFF)
        axes[1].plot(q, -beta*q**3, color=OBS, lw=3)
        for step, data in curves.items():
            if step and not data["best"]:
                continue
            style = dict(color=COLORS[PH] if step else "#686876", ls="--" if step else ":", lw=3)
            axes[0].plot(q, data["energy"], label=f"Шаг {step}" if step else "До обучения", **style)
            axes[1].plot(q, data["force"]+a*q, **style)
        axes[0].set(xlabel="Координата Q", ylabel="U(Q) − U(0)", title="Эффективный потенциал")
        axes[1].set(xlabel="Координата Q", ylabel="F(Q) + $a_D Q$", title="Отклонение от линейной силы")
        legend_below(fig, axes[0], 3)
        save(fig, None, pdf=pdf)

        fig, ax = figure("Валидация Silverbox   /   12 963 точки после инициализации")
        labels = sorted(scores, key=scores.get)
        ax.set_yticks(range(len(labels)), labels)
        bars = ax.barh(range(len(labels)), [scores[k] for k in labels], height=.64, color=[COLORS[k] for k in labels])
        ax.bar_label(bars, fmt="%.3f", padding=8)
        ax.invert_yaxis()
        ax.set(xlabel="RMSE выхода V2, мВ", xlim=(0, max(scores.values())*1.17))
        save(fig, None, pdf=pdf)
