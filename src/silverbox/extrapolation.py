"""Диагностика зафиксированных прогнозов Arrow без повторной подгонки."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .archive_checks import logged
from .data import INIT, load, validation_split
from .final_eval import MANIFEST, OUT, SCORES
from .integration import potential_force
from .neural import Oscillator
from .plot_style import figure, science_style, save, OUT as FIG, PALETTE, INPUT, OBS

LAGS = [1, 9, 18, 45, 90]
SEEDS = (42, 43, 44)
NAMES = ["duffing_corrected", "night01_ph_D", "night01_free_D"]
LABELS = ["Дуффинг + поправка", "pH Neural ODE + D", "Neural ODE + D"]
COLORS = [PALETTE[2], PALETTE[1], PALETTE[0]]


def recent(outside, n):
    """Текущий и n−1 прошлых отсчётов, без повторного счёта перекрытий."""
    return np.convolve(outside, np.ones(n), mode="full")[:len(outside)] > 0


def window_stats(mask, errors):
    result = dict(count=int(mask.sum()), fraction=float(mask.mean()), models={})
    for name, e in errors.items():
        sq = e**2
        result["models"][name] = dict(
            squared_error_share=(sq[:, mask].sum(1)/sq.sum(1)).tolist(),
            rmse_mv=np.sqrt(sq[:, mask].mean(1)).tolist(),
            remaining_rmse_mv=np.sqrt(sq[:, ~mask].mean(1)).tolist())
    return result


def error_arrays(y, scores):
    errors = {}
    for name in NAMES:
        values = []
        for seed in ([None] if name == NAMES[0] else SEEDS):
            row = next(r for r in scores["rows"] if r["group"] == name and r["seed"] == seed)
            filename = name + (f"_{seed}" if seed else "")
            with np.load(OUT/(filename+".npz")) as f:
                e = 1000*(f["arrow_full"][INIT:]-y)
            np.testing.assert_allclose(np.sqrt(np.mean(e**2)), row["rmse_mv"]["arrow_full"])
            values.append(e)
        errors[name] = np.stack(values)
    return errors


@torch.no_grad()
def forces(manifest, x, *, feedthrough=True):
    q = torch.tensor(x, dtype=torch.float64)
    w = manifest["duffing"]
    a, beta = w["a"], w["beta"]
    curves = {"Дуффинг": (a*x**2/2+beta*x**4/4, -a*x-beta*x**3)}
    direct = {}
    for spec in manifest["networks"]:
        cfg = spec["model_config"]
        if spec["series"] != "night01" or cfg["kind"] != "ph" or cfg["feedthrough"] != feedthrough:
            continue
        path = Path("results/neural/night01")/spec["trial"]/"best.pt"
        if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(path)
        model = Oscillator(**cfg)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.double().eval()
        direct[spec["training"]["seed"]] = model.D.item()
        energy = model.potential(q)-model.potential(torch.zeros_like(q))
        curves[f'seed {spec["training"]["seed"]}'] = (energy.numpy(), potential_force(model.potential, q).numpy())
    assert len(curves) == 4
    return curves, direct


def draw_force(ax, x, curves, a, bounds, mode):
    for (name, (u, f)), color in zip(curves.items(), [OBS, *PALETTE[:3]], strict=True):
        ax.plot(x, (u, f, f+a*x)[mode], color=color, label=name, lw=3,
                ls="--" if name == "Дуффинг" else "-")
    ax.set(title=["Потенциал U(Q) − U(0)", "Сила F(Q)", "Нелинейная часть силы F(Q) + aQ"][mode],
           xlabel="Q")
    shade(ax, x, bounds)


def shade(ax, x, bounds):
    ax.set_xlim(x[0], x[-1])
    for edge, bound in zip((x[0], x[-1]), bounds):
        ax.axvspan(min(edge, bound), max(edge, bound), color="#edb24d", alpha=.22)


def plot_physics(fit, z, x, curves, a, bounds):
    fig, axes = figure("За пределами обучающего диапазона V2   /   выделено охрой",
                       2, 2, layout="square_panels")
    bins = np.linspace(x[0], x[-1], 101)
    ax = axes[0, 0]
    for values, name, color in [(fit, "Обучение", OBS), (z, "Arrow", PALETTE[1])]:
        ax.stairs(np.histogram(values, bins)[0]*100/len(values), bins, color=color, label=name)
    ax.set(yscale="log", ylim=(.001, 25), xlabel="(V2 − 0,8 мВ) / 100 мВ",
           ylabel="Доля точек, %", title="Распределение измеренного выхода")
    ax.legend()
    shade(ax, x, bounds)
    for mode, panel in enumerate(axes.flat[1:]):
        draw_force(panel, x, curves, a, bounds, mode)
    axes[0, 1].legend(ncols=2)
    save(fig, "18_extrapolation")


def plot_errors(bins, stats, x, curves, a, bounds):
    fig, axes = figure("Arrow   /   ошибка после больших отклонений V2", 1, 2, layout="search")
    centers = [b["center_mv"] for b in bins]
    for name, label, color in zip(NAMES, LABELS, COLORS):
        for ax, xx, yy in [
            (axes[0], centers, [b["rmse_mv"][name] for b in bins]),
            (axes[1], LAGS, [100*np.array(s["models"][name]["squared_error_share"]) for s in stats.values()])]:
            yy = np.array(yy)
            ax.plot(xx, np.median(yy, axis=1), "o-", color=color, label=label)
            ax.fill_between(xx, yy.min(1), yy.max(1), color=color, alpha=.16)
    axes[0].set(yscale="log", xlabel="|V2 − 0,8 мВ|, мВ", ylabel="RMSE, мВ",
                title="Ошибка при текущей амплитуде")
    axes[0].axvspan(100*max(map(abs,bounds)), 310, color="#edb24d", alpha=.22)
    axes[0].set_xlim(0, 310)
    axes[1].plot(LAGS, [100*s["fraction"] for s in stats.values()], "s--", color=OBS, label="Доля точек")
    axes[1].set(xticks=LAGS, xlabel="Длина окна с момента выхода, отсчёты",
                title="Вклад окон в сумму квадратов ошибок", ylabel="Доля, %")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(fig, "19_amplitude")
    fig, axes = figure("Arrow   /   редкие выходы за обучающий диапазон V2", 1, 2)
    draw_force(axes[0], x, curves, a, bounds, 2)
    axes[0].legend(ncols=2, loc="lower left", fontsize=14)
    shares = np.array([s["models"][NAMES[1]]["squared_error_share"] for s in stats.values()])*100
    xx = np.arange(len(LAGS))
    for offset, values, label, color in [
        (-.19, [s["fraction"]*100 for s in stats.values()], "Доля точек", OBS),
        (.19, np.median(shares, axis=1), "Доля суммы квадратов ошибок", COLORS[1])]:
        bars = axes[1].bar(xx+offset, values, .37, color=color, label=label)
        axes[1].bar_label(bars, labels=[f"{v:.2f}" if v < 1 else f"{v:.1f}" for v in values], fontsize=14, padding=4)
    axes[1].set(xticks=xx, xticklabels=LAGS, ylim=(0, 120), ylabel="Доля, %",
                title="pH Neural ODE + D, медиана по трём seed", xlabel="Окно с момента выхода, отсчёты")
    axes[1].legend(loc="upper left", fontsize=15)
    fig.savefig(FIG/"20_extrapolation_slide.pdf")
    save(fig, "20_extrapolation_slide")


def plot_peak(u, y, outside, errors):
    peak = np.argmax(abs(y))
    part = slice(peak-30, peak+70)
    t = np.arange(-30, 70)
    fig, axes = figure("Arrow   /   окрестность пика |V2|, seed 42", 3, 1, layout="long", sharex=True)
    axes[0].plot(t, 1000*u[part], color=INPUT)
    axes[1].plot(t, 1000*y[part], color=OBS)
    for i in np.flatnonzero(outside[part]):
        for ax in axes:
            ax.axvspan(t[i]-.5, t[i]+.5, color="#edb24d", alpha=.45)
    for name, color, label in zip(NAMES[:2], COLORS, LABELS):
        axes[2].plot(t, errors[name][0, part], color=color, label=label)
    axes[2].legend(ncols=2, loc="upper right", fontsize=14)
    for ax, label in zip(axes, ["V1, мВ", "V2, мВ", "Ошибка, мВ"]):
        ax.set_ylabel(label)
        ax.set_xlim(t[0], t[-1])
    axes[2].set_xlabel("Отсчёты относительно пика |V2|")
    save(fig, "21_arrow_peak")


def main():
    manifest = json.loads(MANIFEST.read_text())
    scores = json.loads(SCORES.read_text())
    train, tests = load()
    fit = (validation_split(train)[0].y-.0008)/.1
    arrow = tests["arrow_full"]
    y = arrow.y[INIT:]
    z = (y-.0008)/.1
    bounds = [fit.min(), fit.max()]
    outside = (z < bounds[0]) | (z > bounds[1])
    errors = error_arrays(y, scores)
    stats = {n:window_stats(recent(outside, n), errors) for n in LAGS}
    edges = [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 310]
    bins = []
    for lo, hi in zip(edges, edges[1:]):
        mask = (100*abs(z) >= lo) & (100*abs(z) < hi)
        bins.append(dict(center_mv=(lo+hi)/2, count=int(mask.sum()),
                         rmse_mv={k:np.sqrt((e[:,mask]**2).mean(1)).tolist() for k,e in errors.items()}))
    assert sum(b["count"] for b in bins) == len(y)
    x = np.linspace(-3.1, 3.1, 621)
    curves, direct = forces(manifest, x)
    a = manifest["duffing"]["a"]
    with logged("extrapolation", "diagnostic", scores["run_id"]) as (client, rid), science_style():
        sensitivity = {}
        fig, panels = figure("Координата Q по измерениям с учётом прямой передачи", 1, 3,
                             layout="comparison", sharey=True)
        for ax, seed in zip(panels, SEEDS):
            d = direct[seed]
            q_train = fit - d*(train.u[:len(fit)]-.006188)/.1
            q_test = z - d*(arrow.u[INIT:]-.006188)/.1
            limits = [q_train.min(), q_train.max()]
            mask = (q_test < limits[0]) | (q_test > limits[1])
            e = errors[NAMES[1]][SEEDS.index(seed)]
            sensitivity[seed] = dict(D=d, train_range=limits, arrow_range=[q_test.min(), q_test.max()],
                                     outside=int(mask.sum()), windows={n:window_stats(recent(mask,n),
                                     {"ph_D":e[None]}) for n in LAGS})
            for values, label, color in [(q_train,"Обучение",OBS), (q_test,"Arrow",PALETTE[1])]:
                hist, edges_q = np.histogram(values, bins=np.linspace(-3.1,3.1,101))
                ax.stairs(100*hist/len(values), edges_q, color=color, label=label)
            shade(ax,x,limits)
            ax.set(yscale="log", ylim=(.001,25), title=f"seed {seed} · {mask.sum()} точек за границами", xlabel="Q")
        panels[0].set_ylabel("Доля точек, %")
        panels[0].legend()
        save(fig, "22_coordinate")
        plot_physics(fit, z, x, curves, a, bounds)
        plot_errors(bins, stats, x, curves, a, bounds)
        plot_peak(arrow.u[INIT:], y, outside, errors)
        table = Path("results/extrapolation.json")
        data = dict(coordinate_check=sensitivity, source=scores["run_id"], seeds=SEEDS, train_range=bounds, arrow_range=[z.min(),z.max()],
                    outside_prefix=int(outside[:32000-INIT].sum()), windows=stats, edges_mv=edges, bins=bins,
                    force={str(q):{k:float(np.interp(q,x,f)) for k,(_,f) in curves.items()}
                           for q in [-3,-2,-1,0,1,2,2.7]})
        table.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
        for n, s in stats.items():
            client.log_metric(rid, "coverage", s["fraction"], step=n)
            for name, row in s["models"].items():
                client.log_metric(rid, name+"_sse_share", np.median(row["squared_error_share"]), step=n)
        for file in [table, Path(__file__), *FIG.glob("18_extrapolation*"), *FIG.glob("19_amplitude*"),
                     *FIG.glob("20_extrapolation_slide*"), *FIG.glob("21_arrow_peak*"), *FIG.glob("22_coordinate*")]:
            client.log_artifact(rid, str(file))


if __name__ == "__main__":
    main()
