"""Повторная сверка прежних результатов и явная регистрация в MLflow."""
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .correction import analyze, SCHROEDER_SHA256
from .data import load, MAT_SHA256, INIT
from .reference import select, verify, REVISION, CHECKSUMS
from .tracking import start_run


@contextmanager
def logged(name, stage, source):
    client, rid = start_run(name, dict(model=name, stage=stage, source=source))
    try:
        client.log_param(rid, "mat_sha256", MAT_SHA256)
        yield client, rid
    except BaseException as exc:
        client.set_tag(rid, "error", str(exc)[:1000])
        client.set_terminated(rid, status="FAILED")
        raise
    client.set_terminated(rid)
    print(name, rid, flush=True)


def repeat():
    with logged("duffing-correction", "transfer", "recheck-07") as (client, rid):
        result = analyze()
        path = Path("results/correction_transfer.json")
        saved = json.loads(path.read_text())
        for part in ("validation", "schroeder"):
            for key, value in result[part].items():
                np.testing.assert_allclose(value, saved[part][key], atol=1e-8)
            client.log_metric(rid, f"rmse_mv_{part}", result[part]["corrected_mv"])
            client.log_metric(rid, f"uncorrected_mv_{part}", result[part]["rmse_mv"])
        for key, value in zip(("slope", "intercept_mv"), result["coef"], strict=True):
            client.log_param(rid, key, value)
        client.log_param(rid, "schroeder_sha256", SCHROEDER_SHA256)
        client.log_param(rid, "initialization_samples", INIT)
        client.log_param(rid, "variant", "l4_d3_h288")
        client.log_param(rid, "warmup", True)
        client.log_artifact(rid, str(path))
        client.log_artifact(rid, "results/duffing_validation.json")
        client.log_artifact(rid, "notebooks/07_duffing_residuals.ipynb")
    train, tests = load()
    for name, model in zip(("ARX", "PNARX"), select(train), strict=True):
        with logged("reference-"+name.lower(), "test", "recheck-published") as (client, rid):
            scores = verify(name, model, tests)
            client.log_param(rid, "revision_authors", REVISION)
            client.log_param(rid, "npz_sha256", CHECKSUMS[name])
            client.log_param(rid, "train_samples", len(train)//2)
            client.log_param(rid, "initialization_samples", model.start)
            client.log_param(rid, "exclude", INIT)
            for key, value in scores.items():
                client.log_metric(rid, "rmse_mv_"+key, float(value))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"reference.json"
                path.write_text(json.dumps(dict(**asdict(model), rmse_mv=scores), default=lambda a: a.tolist()))
                client.log_artifact(rid, str(path))


if __name__ == "__main__":
    repeat()
