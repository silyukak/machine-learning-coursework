"""Сравнение night01 и night02 только на валидации."""
import json
from pathlib import Path

import numpy as np
import torch

from .data import load, validation_split, INIT, MAT_SHA256
from .integration import potential_force
from .neural import Oscillator
from .plot_style import figure, legend_below, save, science_style, OUT, PALETTE
from .tracking import start_run


def read(path):
    return json.loads(path.read_text())


@torch.no_grad()
def report():
    fit, val = validation_split(load()[0])
    weights = read(Path("results/duffing_validation.json"))["runs"]["l4_d3_h288"]["weights"]
    a, beta = weights["a"], weights["beta"]
    rows = []
    curves, axes = figure("Непрерывный прогноз на валидации", 2, 2, layout="learning")
    physics, panels = figure("Порт-гамильтонова сеть с D и модель Дуффинга", 1, 3,
                             layout="comparison")
    q_fit = (fit.y - weights["output_offset"])/.1
    q = torch.linspace(float(q_fit.min()), float(q_fit.max()), 501)
    ref = -a*q-beta*q**3
    for ax, y, title in zip(panels, (a*q**2/2+beta*q**4/4, ref, ref+a*q),
                            ("U(Q) − U(0)", "Сила F(Q)", "Нелинейная часть F(Q) + aQ")):
        ax.plot(q, y, color="black", label="Дуффинг", lw=4)
        ax.set(title=title, xlabel="Q")
    for j, series in enumerate(("night01", "night02")):
        folder = Path("results/neural")/series
        plan = read(folder/"plan.json")
        for i, trial in enumerate(plan):
            path = folder/f"trial-{i:04d}"
            r = read(path/"result.json")
            assert r["mat_sha256"] == MAT_SHA256 and all(r[k] == v for k, v in trial.items())
            cfg = r["training"]
            seed, h = cfg["seed"], cfg["horizon"]
            ph, direct = r["model"] == "ph", r["model_config"]["feedthrough"]
            scores = [item["rmse_mv_validation"] for item in r["history"]]
            epoch = np.argmin(scores).item()+1
            pred = np.load(path/f"validation-{epoch*100:05d}.npy")
            y = val.y[INIT:]
            assert pred.shape == y.shape and len(scores) == cfg["epochs"]
            np.testing.assert_allclose(1000*np.sqrt(np.mean((pred-y)**2)), min(scores), atol=1e-5)
            state = torch.load(path/"best.pt", map_location="cpu", weights_only=True)
            row = dict(series=series, trial=path.name, run_id=(path/"run_id.txt").read_text().strip(),
                       model=r["model"], seed=seed, horizon=h, direct=direct, D=state["D"].item(),
                       epoch=epoch, best_mv=min(scores), best8_mv=min(scores[:8]), step800_mv=scores[7],
                       validation_mv=scores)
            rows.append(row)
            color = PALETTE[seed-42]
            style = "--" if j else "-"
            ax = axes[int(not ph), int(direct)]
            ax.semilogy(range(1, len(scores)+1), scores, style, marker="o" if not j else "s",
                        color=color, label=f"seed {seed}, H={h}")
            ax.set(title=("pH Neural ODE" if ph else "Neural ODE")+(" с D" if direct else " при D = 0"),
                   ylabel="RMSE, мВ", xlabel="Эпоха", xticks=range(1, 11),
                   ylim=(.45, 10) if ph else (1.8, 60))
            if ph and direct:
                model = Oscillator(**r["model_config"])
                model.load_state_dict(state)
                force = potential_force(model.potential, q)
                energy = model.potential(q)-model.potential(torch.zeros(1))
                row.update(b=model.b.item(), c=torch.nn.functional.softplus(model.gamma).item(),
                           force_rms_vs_duffing=((force-ref)**2).mean().sqrt().item())
                for panel, v in zip(panels, (energy, force, force+a*q)):
                    panel.plot(q, v, style, color=color, label=f"seed {seed}, H={h}")
    for fig, ax, name in [(curves, axes[0, 0], "14_night_validation"),
                          (physics, panels[0], "15_night_force")]:
        legend_below(fig, ax, 3)
        save(fig, name)
    table = Path("results/night_validation.json")
    table.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    return table, OUT/"14_night_validation.png", OUT/"15_night_force.png"


if __name__ == "__main__":
    with science_style():
        files = report()
    client, rid = start_run("night-comparison", {"stage":"validation", "model":"summary"})
    try:
        for path in files:
            client.log_artifact(rid, str(path))
        client.set_terminated(rid)
        print(rid)
    except Exception:
        client.set_terminated(rid, status="FAILED")
        raise
