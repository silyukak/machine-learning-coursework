"""Два шага Adam для потенциала и параметров входа и трения."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

from .data import MAT_SHA256, load
from .grid import plan
from .neural import Oscillator
from .search import Trial, run_trials


def physical_plan():
    base = next(t for t in plan() if t.model == "ph" and t.model_config["warmup"])
    for lr, physical in product((.001, .0003), (.005, .01)):
        config = replace(base.training, learning_rate=lr, physical_lr=physical, epochs=2)
        yield Trial(base.model, base.model_config, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    folder = args.directory
    print(run_trials(physical_plan(), lambda name, cfg: Oscillator(**cfg),
                     load()[0], folder, data_sha256=MAT_SHA256, track=True, resume=args.resume))
