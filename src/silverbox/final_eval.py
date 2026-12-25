"""Итоговый прогноз Silverbox по замороженному манифесту."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import nn

from .archive_checks import logged
from .data import INIT, load, validation_split
from .duffing import Duffing, SCALE
from .evaluation import evaluate
from .initialization import centered_input, velocity_weights
from .models import ARX
from .neural import Oscillator

MANIFEST = Path("results/final_models.json")
OUT = Path("results/neural/final")
SCORES = Path("results/final_scores.json")


def duffing_warm(model, u, history):
    q = (history-model.output_offset)/SCALE
    w = centered_input(u)/SCALE
    pos = q[3]
    speed = q[:4] @ velocity_weights(4, 3, 1.)
    y = np.empty_like(u)
    y[:INIT] = history
    for i in range(3, len(u)-1):
        if i == INIT-1:
            pos = q[-1]
        pos, speed = model.step(pos, speed, w[i], w[i+1])
        if i >= INIT-1:
            y[i+1] = model.output_offset+SCALE*pos
    return y


class ParallelLinear(nn.Module):
    """Каждая строка батча использует веса своего обученного экземпляра."""
    def __init__(self, layers):
        super().__init__()
        self.weight = torch.stack([layer.weight for layer in layers])
        self.bias = None if layers[0].bias is None else torch.stack([layer.bias for layer in layers])

    def forward(self, x):
        out = torch.bmm(self.weight, x.unsqueeze(-1)).squeeze(-1)
        return out if self.bias is None else out+self.bias


@torch.no_grad()
def parallel(models, inputs, history):
    model = Oscillator(models[0].kind, warmup=True)
    for i in (0, 2, 4):
        model.net[i] = ParallelLinear([m.net[i] for m in models])
    model.D = torch.stack([m.D for m in models])[:, None]
    if model.kind == "ph":
        for key in ("gamma", "b"):
            setattr(model, key, nn.Parameter(torch.stack([getattr(m, key) for m in models]),
                                             requires_grad=False))
    return model(inputs, history)


def predictions(specs, records):
    models = []
    for spec in specs:
        path = Path("results/neural")/spec["series"]/spec["trial"]/"best.pt"
        if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Веса изменились в {path}")
        cfg = spec["model_config"]
        model = Oscillator(**cfg)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model.eval())
    # Строки разных записей независимы. Дополнение справа отбрасываем.
    n = max(map(len, records.values()))
    inputs = torch.tensor(np.stack([np.pad(r.u, (0, n-len(r))) for r in records.values()]),
                          dtype=torch.float32)
    history = torch.tensor(np.stack([r.y[:INIT] for r in records.values()]), dtype=torch.float32)
    future = parallel([m for m in models for _ in records], inputs.repeat(len(models), 1),
                      history.repeat(len(models), 1)).reshape(len(models), len(records), -1)
    for spec, block in zip(specs, future, strict=True):
        yield spec, {name: np.r_[r.y[:INIT], pred[:len(r)-INIT].numpy()]
                     for (name, r), pred in zip(records.items(), block, strict=True)}


def measure(records, forecasts):
    scores = {}
    for key, record in records.items():
        pred = forecasts[key]
        scores[key] = (evaluate(lambda u, y: pred, record)
                       if np.isfinite(pred).all() else None)
    tail = forecasts["arrow_full"][32000:]-records["arrow_full"].y[32000:]
    scores["arrow_tail"] = float(1000*np.sqrt(np.mean(tail**2))) if np.isfinite(tail).all() else None
    return scores


def summarize(rows):
    groups = {}
    for name in sorted({r["group"] for r in rows}):
        items = [r for r in rows if r["group"] == name]
        groups[name] = {}
        for key in items[0]["rmse_mv"]:
            values = [r["rmse_mv"][key] for r in items]
            groups[name][key] = (None if None in values else
                                 dict(median=median(values), low=min(values), high=max(values)))
    return groups


def main():
    torch.set_num_threads(1)
    manifest = json.loads(MANIFEST.read_text())
    train, tests = load()
    _, val = validation_split(train)
    prefix = tests["arrow_no_extrapolation"]
    for field in ("u", "y"):
        np.testing.assert_array_equal(getattr(prefix, field), getattr(tests["arrow_full"], field)[:32000])
    records = dict(validation=val, multisine=tests["multisine"], arrow_full=tests["arrow_full"])
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []

    def store(group, forecasts, spec=None):
        forecasts["arrow_no_extrapolation"] = forecasts["arrow_full"][:32000]
        scores = measure(dict(validation=val, **tests), forecasts)
        seed = spec["training"]["seed"] if spec else None
        name = f"{group}_{seed}" if spec else group
        with logged(name, "test", "final-1533a6b") as (client, rid):
            client.log_param(rid, "initialization_samples", INIT)
            client.log_param(rid, "train_samples", 52049)
            if spec:
                for k, v in {**spec["training"], "training_run":spec["run_id"],
                             "epoch":spec["epoch"], "sha256":spec["sha256"]}.items():
                    client.log_param(rid, k, v)
                np.testing.assert_allclose(scores["validation"], spec["best_mv"], rtol=0, atol=.001)
            for key, value in scores.items():
                if value is not None:
                    client.log_metric(rid, "rmse_mv_"+key, value)
                else:
                    client.set_tag(rid, "nonfinite_"+key, "true")
            artifact = OUT/(name+".npz")
            np.savez_compressed(artifact, **forecasts)
            client.log_artifact(rid, str(artifact))
            rows.append(dict(group=group, seed=seed, run_id=rid, rmse_mv=scores,
                             training_run=spec["run_id"] if spec else None))

    for name in ("arx", "narx"):
        model = ARX(**manifest[name])
        store(name, {k:model.predict(r.u.copy(), r.y[:INIT].copy()) for k,r in records.items()})
    model = Duffing(**manifest["duffing"])
    raw = {k:duffing_warm(model, r.u.copy(), r.y[:INIT].copy()) for k,r in records.items()}
    store("duffing", raw.copy())
    for k, r in records.items():
        raw[k][INIT:] -= np.polyval(manifest["correction"], 1000*centered_input(r.u[INIT:]))/1000
    store("duffing_corrected", raw)
    for kind in ("free", "ph"):
        specs = [s for s in manifest["networks"] if s["model_config"]["kind"] == kind]
        for spec, forecasts in predictions(specs, records):
            suffix = "_D" if spec["model_config"]["feedthrough"] else ""
            store(spec["series"]+"_"+kind+suffix, forecasts, spec)
    with logged("final-summary", "test", "final-1533a6b") as (client, rid):
        groups = summarize(rows)
        SCORES.write_text(json.dumps(dict(run_id=rid, groups=groups, rows=rows),
                                    indent=2, allow_nan=False)+"\n")
        for group, metrics in groups.items():
            for key, stat in metrics.items():
                if stat:
                    client.log_metric(rid, group+"_"+key+"_median_mv", stat["median"])
        for path in (MANIFEST, SCORES, Path("docs/final_protocol.md"), Path(__file__)):
            client.log_artifact(rid, str(path))


if __name__ == "__main__":
    main()
