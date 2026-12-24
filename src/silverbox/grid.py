"""Малая сетка Adam и оценки скорости, только на официальном train."""
import argparse
from itertools import product
from pathlib import Path

from .data import INIT, MAT_SHA256, load
from .initialization import V1_OFFSET_V
from .neural import Oscillator
from .search import Trial, run_trials
from .training import TrainConfig


def plan(device="cuda", seed=42, batches=100, epochs=1):
    for warmup, lr, kind in product((False, True), (.001, .003), ("free", "ph")):
        settings = dict(kind=kind, warmup=warmup, feedthrough=False, width=16,
                        scale=.1, input_offset=V1_OFFSET_V, output_offset=.0008,
                        substeps=2, period=9.)
        config = TrainConfig(seed, INIT, 36, 256, epochs, batches, lr, device=device)
        yield Trial(kind, settings, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--track", action="store_true")
    args = parser.parse_args()
    trials = plan(args.device, args.seed, args.batches, args.epochs)
    rows = run_trials(trials, lambda name, cfg: Oscillator(**cfg), load()[0],
                      args.output, data_sha256=MAT_SHA256, track=args.track)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
