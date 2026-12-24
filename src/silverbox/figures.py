"""Общий набор графиков Silverbox. Сигналы и ошибки на графиках в мВ."""

import numpy as np
from scipy import signal

from .plot_style import (COLORS, DUFF, FIX, FREE, INPUT, OBS, PALETTE, PH,
                         figure, legend_below, save)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def intervals(y, length=90):
    """Одни и те же фрагменты независимо от модели. Типичный по RMS измерения."""
    levels = np.sqrt(np.convolve(y*y, np.ones(length)/length, mode="valid"))
    mid = int(np.argmin(abs(levels-np.median(levels))))
    peak = int(np.clip(np.argmax(abs(y))-length//2, 0, len(y)-length))
    return [(label, slice(i, i+length)) for label, i in
            zip(("Старт", "Типичный уровень V2", "Пик |V2|"), (0, mid, peak), strict=True)]


def overview(u, y, preds, dt):
    fig, axes = figure("Валидация   /   один непрерывный прогноз", 4,
                       layout="overview", sharex=True, height_ratios=[1, 1, 1, 1.3])
    t = np.arange(len(y))*dt
    axes[0].plot(t, u, lw=.5, color=INPUT)
    axes[1].plot(t, y, lw=.5, color=OBS)
    for name in (FREE, PH):
        axes[2].plot(t, preds[name], lw=.55, color=COLORS[name], label=name, alpha=.85)
    lim = max(abs(np.array(axes[1].get_ylim())).max(), abs(np.array(axes[2].get_ylim())).max())
    for ax in axes[1:3]:
        ax.set_ylim(-lim, lim)
    for name, pred in preds.items():
        local = np.sqrt(np.convolve((pred-y)**2, np.ones(90)/90, mode="valid"))
        axes[3].semilogy(t[89:], local, lw=1.1, color=COLORS[name], label=name)
    legend_below(fig, axes[3], 3)
    for ax, label in zip(axes, ("Вход V1", "Измерение V2", "Прогноз V2", "RMSE за 90 точек")):
        ax.set_ylabel(label+", мВ")
        ax.set_xlim(0, t[-1])
        for _, part in intervals(y):
            ax.axvspan(t[part.start], t[part.stop-1], alpha=.13, color="#e89512")
    axes[-1].set_xlabel("Время от первого прогноза, с")
    save(fig, "02_overview")


def time_panel(axes, u, y, preds, dt, names, part):
    t = 1000*dt*np.arange(part.stop-part.start)
    axes[0].plot(t, u[part], color=INPUT)
    axes[1].plot(t, y[part], color=OBS, lw=3, label="Измерение")
    axes[2].axhline(0, color=OBS, lw=.9)
    for k, name in enumerate(names):
        curve = preds[name][part]
        axes[1].plot(t, curve, ["--", ":"][k], lw=2.5, color=COLORS[name], label=name)
        axes[2].plot(t, curve-y[part], lw=2, color=COLORS[name])
    axes[2].set_xlabel("Время внутри фрагмента, мс")
    axes[2].set_xlim(0, t[-1])


def time_labels(axes):
    for ax, label in zip(axes, ("Вход V1, мВ", "Выход V2, мВ", "Ошибка, мВ")):
        ax.set_ylabel(label)


def fragments(u, y, preds, dt, names, filename, title):
    fig, axes = figure(title, 3, 3, layout="windows", sharex="col", sharey="row",
                       height_ratios=[.85, 1.45, 1])
    for j, (label, part) in enumerate(intervals(y)):
        heading = f"{label} · шаги {part.start+1}–{part.stop}"
        axes[0, j].set_title(heading)
        time_panel(axes[:, j], u, y, preds, dt, names, part)
        single, column = figure(heading, 3, layout="short", sharex=True, height_ratios=[1, 1.35, 1])
        time_panel(column, u, y, preds, dt, names, part)
        time_labels(column)
        legend_below(single, column[1], 3)
        save(single, filename+"_"+("start", "typical", "peak")[j])
    time_labels(axes[:, 0])
    legend_below(fig, axes[1, 1], 3)
    save(fig, filename)


def coverage(fit, val, tests, *, pdf=None):
    fig, axes = figure("Режимы Silverbox   /   среднеквадратичные уровни по блокам из 256 точек",
                       2, 3, layout="signals" if pdf is None else "slide", sharex="col", sharey="row")
    for j, (name, data) in enumerate([("Подгонка и валидация", None),
                                      ("Тест Multisine", tests["multisine"]),
                                      ("Тест Arrow", tests["arrow_full"])]):
        axes[0, j].set_title(name)
        for i, (key, color) in enumerate([("u", INPUT), ("y", OBS)]):
            ax = axes[i, j]
            records = [fit, val] if data is None else [data]
            start = 0
            for record in records:
                x = getattr(record, key)*1000
                blocks = x[:len(x)//256*256].reshape(-1, 256)
                ax.plot((start+128+np.arange(len(blocks))*256)*record.sampling_time,
                        np.sqrt((blocks**2).mean(1)), color=color, lw=1.4)
                start += len(x)
            if j != 1:
                cut = len(fit) if j == 0 else 32000
                ax.axvspan(cut*fit.sampling_time, start*fit.sampling_time, color="#f4ba56", alpha=.28,
                           label="Валидация" if j == 0 else "Последние 8 475 точек")

            ax.set_xlim(0, start*fit.sampling_time)
        axes[1, j].set_xlabel("Время, с")
    for group in axes:
        group[0].set_ylim(0, group[0].get_ylim()[1]*1.18)
    for ax in (axes[0, 0], axes[0, 2]):
        ax.legend(loc="upper left", frameon=True, borderaxespad=.12, borderpad=.15)
    axes[0, 0].set_ylabel("RMS входа V1, мВ")
    axes[1, 0].set_ylabel("RMS выхода V2, мВ")
    save(fig, "01_signals", pdf=pdf)


def residuals(x, y, preds, dt):
    fig, axes = figure("Ошибки на валидации   /   включая старт", 2, 2, layout="square_panels")
    groups = np.array_split(np.argsort(abs(x)), 20)
    levels = [abs(x[g]).mean() for g in groups]
    for name in (FREE, PH, DUFF, FIX):
        e = preds[name]-y
        style = dict(label=name, color=COLORS[name], lw=1.5)
        ac = signal.correlate(e-e.mean(), e-e.mean(), method="fft")[len(e)-1:]
        axes[0, 0].plot(ac[:61]/ac[0], **style)
        f, power = signal.welch(e, fs=1/dt, nperseg=1024)
        axes[0, 1].semilogy(f, power, **style)
        axes[1, 0].semilogy(levels, [rms(e[g]) for g in groups], ".-", **style)
        lags = np.arange(37)
        axes[1, 1].plot(lags, [np.corrcoef(e[k:], x[:len(x)-k])[0, 1] for k in lags], **style)
    axes[0, 0].set(xlabel="Лаг, отсчёты", ylabel="Автокорреляция ошибки")
    axes[0, 1].set(xlabel="Частота, Гц", ylabel="Спектральная плотность, мВ²/Гц")
    axes[1, 0].set(xlabel="Модуль центрированного V1, мВ", ylabel="RMSE, мВ")
    axes[1, 1].set(xlabel="Лаг входа, отсчёты", ylabel="Корреляция ошибки с V1")
    legend_below(fig, axes[0, 1], 4)
    save(fig, "06_residuals")


def training(rows, weights):
    fig, axes = figure("Обучение pH Neural ODE   /   шаг Adam сети и шаг для b, γ", 2, 3, layout="learning")
    for color, row in zip(PALETTE, rows, strict=True):
        t = row["training"]
        label = f'{t["learning_rate"]}  /  {t["physical_lr"]}'
        logs = row["steps"]
        for ax, key in zip(axes.flat, ("window_rmse_mv", "score", "gradient_norm", "b", "c", "force")):
            if key == "score":
                ax.plot([h["epoch"]*t["batches_per_epoch"] for h in row["history"]],
                        [h["rmse_mv_validation"] for h in row["history"]], "o-", color=color)
            elif key == "force":
                ax.plot(row["force_steps"], row["force_rms"], "o-", color=color)
            else:
                ax.plot([h["step"] for h in logs if key in h],
                        [h[key] for h in logs if key in h], color=color, label=label)
    for ax, title in zip(axes.flat, ("Окна обучения · RMSE, мВ", "Валидация · RMSE, мВ", "Норма градиента",
                                     "Усиление входа b", "Трение c", "RMS разности сил с Дуффингом")):
        ax.set_title(title)
        ax.set_xlabel("Обновления Adam")
    for ax in axes[0]:
        ax.set_yscale("log")
    for ax, key in zip(axes[1], ("b", "c")):
        ax.axhline(weights[key], ls=":", lw=2, color=OBS, label="Дуффинг")
    legend_below(fig, axes[1, 0], 5)
    save(fig, "07_training")


def potential(q_fit, x, snapshots, weights):
    a, beta = weights["a"], weights["beta"]
    linear = a*x
    fig, axes = figure("Что изменилось в потенциале и силе   /   лучшая pH-модель", 2, 2, layout="square_panels")
    axes[0, 0].hist(q_fit, bins=60, color=INPUT)
    axes[0, 0].set_ylabel("Отсчёты подгонки")
    for title, ax, reference, field in [
        ("Потенциал U(Q) − U(0)", axes[0, 1], linear*x/2 + beta*x**4/4, "energy"),
        ("Сила F(Q)", axes[1, 0], -linear-beta*x**3, "force"),
        ("Отклонение от линейной силы  F(Q) + $a_D Q$", axes[1, 1], -beta*x**3, "extra"),
    ]:
        ax.plot(x, reference, color=OBS, lw=2.3, label="Дуффинг")
        for step, data in snapshots.items():
            first, best = step == 0, data["best"]
            values = data["force"]+linear if field == "extra" else data[field]
            ax.plot(x, values, ":" if first else "--" if best else "-.",
                    color="#74747e" if first else COLORS[PH] if best else INPUT, lw=2,
                    label="До обучения" if first else f"Шаг {step}" + (" · лучший" if best else ""))
        ax.set_title(title)
    axes[0, 0].set_title("Покрытие координаты")
    legend_below(fig, axes[0, 1], 4)
    for ax in axes.flat:
        ax.set_xlabel("Q")
        ax.set_xlim(x.min(), x.max())
    save(fig, "08_force")


def quality(scores, external, transfer):
    fig, axes = figure("Качество по режимам   /   RMSE, мВ   ·   меньше лучше", 1, 3,
                       layout="comparison", width_ratios=[1.25, 1.15, 1.6])
    ax = axes[0]
    for i, (name, value) in enumerate(sorted(scores.items(), key=lambda p:p[1])):
        ax.barh(i, value, color=COLORS[name], height=.62)
        ax.text(value+.02*max(scores.values()), i, f"{value:.3f}", va="center")
    ax.set_yticks(range(len(scores)), sorted(scores, key=scores.get))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.38*max(scores.values()))
    ax.set_title("Валидация · SNLS80mV")
    for j, k in enumerate(("rmse_mv", "corrected_mv")):
        bars = axes[1].bar(np.arange(2)+.18*(2*j-1), [transfer[key][k] for key in ("validation","schroeder")],
                           width=.34, color=COLORS[(DUFF,FIX)[j]], label=(DUFF,FIX)[j])
        axes[1].bar_label(bars, fmt="%.3f", padding=3)
    axes[1].set_xticks([0,1], ["Валидация", "Шрёдер"])
    axes[1].set_ylim(0,1.52)
    legend_below(fig, axes[1], 2)
    axes[1].set_title("Перенос поправки")
    matrix = np.array([[metrics[k] for k in ("multisine", "arrow_no_extrapolation", "arrow_full")]
                       for metrics in external.values()])
    ax = axes[2]
    ax.grid(False)
    ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(3), ["Multisine", "Arrow\nпрефикс", "Arrow\nполный"])
    ax.set_yticks(range(len(matrix)), list(external))
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white" if value>8 else OBS)
    ax.set_title("Официальные тесты")
    save(fig, "09_quality")


def search_plot(previous, rows):
    fig, axes = figure("Подбор параметров   /   непрерывная валидация, мВ", 1, 2, layout="search")
    for ax, trials, labels in [(axes[0], previous, ["Без прогрева", "С прогревом"]),
                               (axes[1], rows, ["100 шагов", "200 шагов"])]:
        if trials is previous:
            pairs = [(r, s) for r, s in zip(trials[:4], trials[4:])]
            entries = [[r["rmse_mv_validation"] for r in pair] for pair in pairs]
            groups = [f'{r["model"]}   {r["training"]["learning_rate"]}' for r, _ in pairs]
            ax.set_title("Общий шаг Adam · 100 обновлений")
        else:
            entries = [[h["rmse_mv_validation"] for h in r["history"]] for r in rows]
            groups = [f'{r["training"]["learning_rate"]} / {r["training"]["physical_lr"]}' for r in rows]
            ax.set_title("pH · шаги сети и физических параметров")
        for j in range(2):
            bars = ax.barh(np.arange(4)+.18*(2*j-1), np.array(entries)[:,j],
                           height=.35, label=labels[j], color=[INPUT, "#cb5926"][j])
            ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_yticks(range(4), groups)
        ax.set_xlim(0, np.max(entries)*1.22)
        ax.set_ylim(4.6,-.55)
        ax.legend(ncol=2, loc="lower center")
    save(fig, "10_search")


def transfer_plot(x, e, corrected, transfer):
    fig, axes = figure("Что объясняет поправка к выходу Дуффинга?", 1, 3, layout="correction")
    limits = np.array([x.min(), x.max()])
    bound = max(4, np.ceil(max(abs(e).max(), abs(corrected).max())))
    for ax, values, title, color in [(axes[0], e, "До поправки", COLORS[DUFF]),
                                     (axes[1], corrected, "После поправки", COLORS[FIX])]:
        ax.scatter(x, values, s=2, color=color, alpha=.14, linewidths=0)
        ax.axhline(0, color=OBS, lw=.8)
        ax.set(xlabel="Центрированный вход V1, мВ", ylabel="Ошибка V2, мВ",
               title=title, ylim=(-bound, bound))
    axes[0].plot(limits, np.polyval(transfer["coef"], limits), color=OBS, label="Оценка на подгонке")
    axes[0].legend(loc="upper left")
    bins = transfer["abs_input_bins"]
    for key, name in (("rmse_mv", DUFF), ("corrected_mv", FIX)):
        axes[2].plot(np.arange(len(bins)), [r[key] for r in bins], "o-", color=COLORS[name], label=name)
    axes[2].set_xticks(range(4), ["0–10", "10–20", "20–40", "≥40"])
    axes[2].set(xlabel="Модуль центрированного V1, мВ", ylabel="RMSE, мВ",
                title="Валидация по амплитуде", ylim=(0, 2.1))
    legend_below(fig, axes[2], 2)
    save(fig, "11_correction")


def arrow(u, y, preds, dt):
    fig, axes = figure("Arrow   /   рост амплитуды гауссовского входа", 3, layout="long", sharex=True)
    t = np.arange(len(y))*dt
    axes[0].plot(t, u, color=INPUT, lw=.45)
    axes[1].plot(t, y, color=OBS, lw=.45)
    for name, pred in preds.items():
        local = np.sqrt(np.convolve((y-pred)**2, np.ones(512)/512, mode="valid"))
        axes[2].semilogy(t[511:], local, lw=1.5, color=COLORS[name], label=name)
    for ax, label in zip(axes, ("Вход V1", "Измерение V2", "RMSE за 512 точек")):
        ax.set_ylabel(label+", мВ")
        ax.set_xlim(0, t[-1])
        ax.axvspan(t[-8475], t[-1], color="#f4ba56", alpha=.28, label="Последние 8 475 точек")
    legend_below(fig, axes[2], 3)
    axes[2].set_xlabel("Время от первого прогноза, с")
    save(fig, "12_arrow")
