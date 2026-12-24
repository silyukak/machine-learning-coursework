"""Сводка малой сетки и диагностика силы по сохранённым весам."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import MAT_SHA256, load, validation_split
from .integration import potential_force
from .neural import Oscillator
from .training import load_best, seed_everything


def report(directory):
    trials = json.loads((directory / "plan.json").read_text())
    rows = [json.loads(line) for line in (directory / "summary.jsonl").read_text().splitlines()]
    if len(trials) != len(rows):
        raise ValueError("Серия ещё не завершена")
    best = {}
    for i, (trial, row) in enumerate(zip(trials, rows, strict=True)):
        if row["trial"] != f"trial-{i:04d}":
            raise ValueError("Нарушена нумерация")
        row.update(trial)
        if row["status"] != "ok":
            continue
        model = trial["model"]
        run = json.loads((directory / row["trial"] / "result.json").read_text())
        if (run["mat_sha256"] != MAT_SHA256 or run["training"] != trial["training"]
                or run["model_config"] != trial["model_config"]
                or run["rmse_mv"]["validation"] != row["rmse_mv_validation"]):
            raise ValueError("Параметры или результат расходятся с планом и сводкой")
        row["hardware"] = run["hardware"]
        if model not in best or row["rmse_mv_validation"] < best[model]["rmse_mv_validation"]:
            best[model] = row
    return rows, best


@torch.no_grad()
def plot(best, path):
    import matplotlib.pyplot as plt

    fit, _ = validation_split(load()[0])
    cfg = best["model_config"]
    q_fit = (fit.y-cfg["output_offset"])/cfg["scale"]
    x = torch.linspace(float(q_fit.min()), float(q_fit.max()), 501)
    seed_everything(best["training"]["seed"])
    model = Oscillator(**cfg)
    initial_force = potential_force(model.potential, x)
    initial_potential = model.potential(x) - model.potential(torch.zeros_like(x))
    load_best(model, path / best["trial"])
    force = potential_force(model.potential, x)
    potential = model.potential(x) - model.potential(torch.zeros_like(x))
    snapshot = json.loads(Path("results/duffing_validation.json").read_text())
    weights = snapshot["runs"]["l4_d3_h288"]["weights"]
    a, beta = weights["a"], weights["beta"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    axes[0].hist(q_fit, bins=60, color="#287878", alpha=.85)
    axes[0].set(title="Покрытие при подгонке", ylabel="Число отсчётов")
    for ax, title, observed, reference, initial in [
        (axes[1], "Потенциал U(Q) − U(0)", potential, a*x**2/2 + beta*x**4/4, initial_potential),
        (axes[2], "Восстанавливающая сила", force, -a*x - beta*x**3, initial_force),
    ]:
        ax.plot(x, initial, ":", color="#515365", lw=2, label="До обучения")
        ax.plot(x, reference, color="#287878", lw=2, label="Дуффинг")
        ax.plot(x, observed, "--", color="#ba4e20", lw=2, label="pH Neural ODE")
        ax.set_title(title)
        ax.legend()
    for ax in axes:
        ax.set_xlabel("Q")
        ax.grid(alpha=.2)
    fig.savefig("results/grid_force.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    rows, best = report(folder)
    summary = dict(mat_sha256=MAT_SHA256, best={k: v["trial"] for k, v in best.items()}, rows=rows)
    Path("results/grid_validation.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    if "ph" in best:
        plot(best["ph"], folder)
